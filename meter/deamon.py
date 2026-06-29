import asyncio
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, Callable
from dataclasses import dataclass

from ..models.base import SessionStatus, RefundStatus, ParkingSession
from ..models.database import Database
from .lightning import LightningService


@dataclass
class MeterConfig:
    poll_interval_ms: int = 1000
    grace_period_secs: int = 15
    max_session_mins: int = 120
    sats_per_min: int = 5
    sensor_simulated: bool = True


class ZapParkMeter:
    def __init__(self, bay_id: str, db: Database, lightning: LightningService, config: MeterConfig = MeterConfig()):
        self.bay_id = bay_id
        self.db = db
        self.lightning = lightning
        self.config = config

        self._running = False
        self._task = None
        self._handlers: Dict[str, list] = {}

        self._active_session_id: Optional[str] = None
        self._locked = True
        self._simulated_car_present = False

        self.total_sessions = 0
        self.total_minutes_parked = 0.0
        self.total_earned_sats = 0
        self.total_refunded_sats = 0

    # -- events --
    def on(self, event: str, handler: Callable):
        self._handlers.setdefault(event, []).append(handler)

    def _emit(self, event: str, data: Dict[str, Any]):
        for h in self._handlers.get(event, []):
            try:
                h(data)
            except Exception as e:
                print(f"Event handler error: {e}")

    # -- lifecycle --
    def start(self):
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run())
        self._emit("started", {"bay_id": self.bay_id, "config": self.config.__dict__})

    def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None
        self._emit("stopped", {"bay_id": self.bay_id})

    async def _run(self):
        try:
            while self._running:
                await self._tick()
                await asyncio.sleep(self.config.poll_interval_ms / 1000.0)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self._emit("error", {"error": str(e)})

    async def _tick(self):
        try:
            car_present = self._read_sensor()
            if self._active_session_id:
                await self._monitor_active_session(car_present)
            elif not self._locked:
                self._lock_bay()

            self._emit("tick", {
                "bay_id": self.bay_id, "locked": self._locked,
                "car_present": car_present, "active_session_id": self._active_session_id
            })
        except Exception as e:
            self._emit("error", {"context": "tick", "error": str(e)})

    # -- sensor / relay --
    def _read_sensor(self) -> bool:
        return self._simulated_car_present if self.config.sensor_simulated else False  # real GPIO read goes here

    def set_simulated_car_present(self, present: bool):
        self._simulated_car_present = present

    async def _monitor_active_session(self, car_present: bool):
        session = self.db.get_session(self._active_session_id)
        if session is None or session.status != SessionStatus.ACTIVE:
            self._lock_bay()
            self._active_session_id = None
        elif car_present:
            self._unlock_bay()
        else:
            await self.end_session(self._active_session_id, reason="sensor_departure")

    def _unlock_bay(self):
        if self._locked:
            self._locked = False
            self._emit("bay_unlocked", {"bay_id": self.bay_id})

    def _lock_bay(self):
        if not self._locked:
            self._locked = True
            self._emit("bay_locked", {"bay_id": self.bay_id})

    # -- session lifecycle --
    async def request_session(self) -> Dict[str, Any]:
        """Driver scanned the QR — create a hold invoice for the max session duration."""
        try:
            amount_sats = self.config.max_session_mins * self.config.sats_per_min
            memo = f"ZapPark bay {self.bay_id} — max {self.config.max_session_mins} min"

            invoice = await self.lightning.create_hold_invoice(
                amount_sats=amount_sats, memo=memo, expiry_secs=self.config.max_session_mins * 60
            )
            session_id = str(uuid.uuid4())

            self.db.create_session(ParkingSession(
                id=session_id, bay_id=self.bay_id, status=SessionStatus.PENDING,
                payment_hash=invoice.payment_hash, max_sats=amount_sats,
                rate_sats_per_min=self.config.sats_per_min
            ))

            self._emit("invoice_created", {
                "bay_id": self.bay_id, "session_id": session_id, "amount_sats": amount_sats,
                "payment_hash": invoice.payment_hash, "payment_request": invoice.payment_request, "memo": memo
            })

            asyncio.create_task(self._await_htlc_accept(session_id, invoice.payment_hash))
            return {"session_id": session_id, "payment_request": invoice.payment_request, "amount_sats": amount_sats}

        except Exception as e:
            self._emit("error", {"context": "request_session", "error": str(e)})
            raise

    async def _await_htlc_accept(self, session_id: str, payment_hash: str):
        """Wait for the driver's HTLC to be accepted (held), then activate the session."""
        try:
            if not await self.lightning.wait_for_htlc_accepted(payment_hash):
                self.db.update_session_status(session_id, SessionStatus.EXPIRED)
                self._emit("session_expired", {"session_id": session_id})
                return

            self.db.activate_session(session_id, started_at=datetime.now())
            self._active_session_id = session_id
            self.total_sessions += 1
            self._emit("session_active", {"bay_id": self.bay_id, "session_id": session_id, "payment_hash": payment_hash})

        except Exception as e:
            self.db.update_session_status(session_id, SessionStatus.PAYMENT_FAILED)
            self._emit("payment_failed", {"session_id": session_id, "payment_hash": payment_hash, "error": str(e)})

    async def end_session(self, session_id: str, reason: str = "manual"):
        """End an active session — settle actual usage, refund the rest."""
        session = self.db.get_session(session_id)
        if session is None or session.status != SessionStatus.ACTIVE:
            return

        self.db.update_session_status(session_id, SessionStatus.ENDING)
        try:
            elapsed_mins = (datetime.now() - session.started_at).total_seconds() / 60.0
            sats_owed = min(max(1, int(elapsed_mins * session.rate_sats_per_min)), session.max_sats)

            await self.lightning.settle_hold_invoice(payment_hash=session.payment_hash, settle_amount_sats=sats_owed)
            self.db.complete_session(session_id, ended_at=datetime.now(), elapsed_mins=elapsed_mins, settled_sats=sats_owed)

            self.total_minutes_parked += elapsed_mins
            self.total_earned_sats += sats_owed
            self._emit("session_ended", {
                "bay_id": self.bay_id, "session_id": session_id,
                "elapsed_mins": round(elapsed_mins, 2), "settled_sats": sats_owed, "reason": reason
            })

            refund_sats = session.max_sats - sats_owed
            if refund_sats > 0:
                await self._issue_refund(session_id, session.driver_pubkey, refund_sats)

        except Exception as e:
            self._emit("error", {"context": "end_session", "session_id": session_id, "error": str(e)})
        finally:
            self._active_session_id = None
            self._lock_bay()

    async def _issue_refund(self, session_id: str, driver_pubkey: Optional[str], refund_sats: int):
        """Refund unused sats — keysend to driver's node if known, else mark for manual claim."""
        if not driver_pubkey:
            self.db.record_refund(session_id, refund_sats, RefundStatus.MANUAL_CLAIM)
            self._emit("refund_manual_claim_required", {"session_id": session_id, "refund_sats": refund_sats})
            return

        try:
            await self.lightning.send_keysend(driver_pubkey, refund_sats, memo=f"ZapPark refund {session_id}")
            self.db.record_refund(session_id, refund_sats, RefundStatus.SENT)
            self.total_refunded_sats += refund_sats
            self._emit("refund_sent", {"session_id": session_id, "driver_pubkey": driver_pubkey, "refund_sats": refund_sats})
        except Exception as e:
            self.db.record_refund(session_id, refund_sats, RefundStatus.PENDING)
            self._emit("refund_failed", {"session_id": session_id, "refund_sats": refund_sats, "error": str(e)})

    # -- reporting --
    def get_status(self) -> Dict[str, Any]:
        return {"bay_id": self.bay_id, "active": self._active_session_id is not None,
                "locked": self._locked, "session_id": self._active_session_id}

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_sessions": self.total_sessions,
            "total_minutes_parked": round(self.total_minutes_parked, 2),
            "earned_sats": self.total_earned_sats,
            "refunded_sats": self.total_refunded_sats,
            "net_sats": self.total_earned_sats - self.total_refunded_sats
        }