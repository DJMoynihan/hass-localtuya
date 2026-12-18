"""Tests for confirming control commands (confirm_commands option)."""

import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from custom_components.localtuya import coordinator
from custom_components.localtuya.const import CONF_CONFIRM_COMMANDS
from custom_components.localtuya.core.pytuya import (
    CommandNotConfirmed,
    TuyaProtocol,
)
from custom_components.localtuya.core.pytuya.const import CMDType, TuyaMessage

from . import DEVICE_CONFIG, DEVICE_NAME, create_entry

# tests/__init__.init() replaces these asyncio functions for the platform tests;
# keep the real ones so these tests get a working event loop whatever the order.
REAL_GET_RUNNING_LOOP = asyncio.get_running_loop
REAL_CREATE_TASK = asyncio.create_task


@pytest.fixture(autouse=True)
def real_asyncio(monkeypatch):
    monkeypatch.setattr(asyncio, "get_running_loop", REAL_GET_RUNNING_LOOP)
    monkeypatch.setattr(asyncio, "create_task", REAL_CREATE_TASK)


class Listener:
    def __init__(self):
        self.sub_devices = {}
        self.statuses = []

    def status_updated(self, status):
        self.statuses.append(dict(status))

    def disconnected(self, exc=""):
        pass


def make_protocol(cache=None):
    listener = Listener()
    protocol = TuyaProtocol(
        "767823809c9c1f458745", "wV[NcWGUSFF`dSgO", 3.5, False, listener
    )
    protocol.dps_cache = {"parent": dict(cache or {})}
    protocol._listener_ref = listener  # keep the weakref alive
    return protocol


def push_status(protocol, dps):
    """Feed a STATUS push through the real dispatcher callback."""
    protocol._decode_payload = lambda _payload: {"dps": dps}
    msg = TuyaMessage(seqno=0, cmd=CMDType.STATUS, retcode=0, payload=b"x", crc=0)
    protocol.dispatcher.callback_status_update(msg)


async def test_confirmed_when_device_reports_change():
    protocol = make_protocol({"1": True, "3": False})

    async def set_dps(dps, cid=None):
        # Device ACKs, then pushes the new state shortly after.
        asyncio.get_running_loop().call_later(0.05, push_status, protocol, dps)
        return None

    protocol.set_dps = AsyncMock(side_effect=set_dps)
    await protocol.set_dps_confirmed({"1": False}, timeout=1)
    protocol.set_dps.assert_awaited_once()
    assert protocol.dps_cache["parent"]["1"] is False
    assert protocol._confirm_waiters == []


async def test_ack_without_status_raises():
    """The stalled state: empty ACK, no STATUS, so the command is not confirmed."""
    protocol = make_protocol({"1": True})
    protocol.set_dps = AsyncMock(return_value=None)

    with pytest.raises(CommandNotConfirmed):
        await protocol.set_dps_confirmed({"1": False}, timeout=0.1)
    assert protocol._confirm_waiters == []


async def test_unrelated_status_does_not_confirm():
    protocol = make_protocol({"1": True, "3": False})

    async def set_dps(dps, cid=None):
        asyncio.get_running_loop().call_later(0.02, push_status, protocol, {"3": True})

    protocol.set_dps = AsyncMock(side_effect=set_dps)
    with pytest.raises(CommandNotConfirmed):
        await protocol.set_dps_confirmed({"1": False}, timeout=0.1)


async def test_unchanged_value_is_not_waited_for():
    """Devices don't report a DP that didn't change, so don't wait for it."""
    protocol = make_protocol({"1": True})
    protocol.set_dps = AsyncMock(return_value=None)

    await protocol.set_dps_confirmed({"1": True}, timeout=0.1)
    protocol.set_dps.assert_awaited_once()


async def test_never_reported_dp_is_not_waited_for():
    """DPs never seen in a status may be write-only (e.g. IR codes)."""
    protocol = make_protocol({"1": True})
    protocol.set_dps = AsyncMock(return_value=None)

    await protocol.set_dps_confirmed({"201": "abc"}, timeout=0.1)
    protocol.set_dps.assert_awaited_once()


async def test_session_cleanup_fails_pending_confirmation():
    protocol = make_protocol({"1": True})

    async def set_dps(dps, cid=None):
        asyncio.get_running_loop().call_later(0.02, protocol.clean_up_session)

    protocol.set_dps = AsyncMock(side_effect=set_dps)
    with pytest.raises(ConnectionAbortedError):
        await protocol.set_dps_confirmed({"1": False}, timeout=1)
    assert protocol._confirm_waiters == []


def make_device(confirm=True):
    config = {
        **DEVICE_CONFIG,
        "protocol_version": "3.5",
        CONF_CONFIRM_COMMANDS: confirm,
        "entities": [],
    }
    hass = HomeAssistant("")
    entry = ConfigEntry(**create_entry({DEVICE_NAME: config}))
    hass.data.setdefault("localtuya", {entry.entry_id: Mock()})
    device = coordinator.TuyaDevice(hass, entry, config)

    interface = Mock()
    interface.is_connected = True
    interface.set_dps = AsyncMock(return_value=None)
    interface.set_dps_confirmed = AsyncMock(return_value=None)
    interface.clean_up_session = Mock()
    device._interface = interface
    return device, interface


async def test_coordinator_uses_plain_set_dps_when_option_off():
    device, interface = make_device(confirm=False)
    await device.set_dps({"1": False})
    interface.set_dps.assert_awaited_once_with({"1": False}, cid=None)
    interface.set_dps_confirmed.assert_not_awaited()


async def test_coordinator_reconnects_and_requeues_once():
    device, interface = make_device(confirm=True)
    interface.set_dps_confirmed.side_effect = CommandNotConfirmed("no status")

    await device.set_dps({"1": False})

    interface.set_dps_confirmed.assert_awaited_once_with({"1": False}, cid=None)
    interface.clean_up_session.assert_called_once()
    # Re-queued for _make_connection() to resend after reconnecting.
    assert device._pending_status == {"1": False}
    assert device._unconfirmed_resent is True


async def test_coordinator_gives_up_after_one_resend():
    device, interface = make_device(confirm=True)
    interface.set_dps_confirmed.side_effect = CommandNotConfirmed("no status")
    device._unconfirmed_resent = True  # this is already the resend

    await device.set_dps({"1": False})

    interface.clean_up_session.assert_not_called()
    assert device._pending_status == {}
    assert device._unconfirmed_resent is False


async def test_coordinator_resets_resend_flag_on_success():
    device, interface = make_device(confirm=True)
    device._unconfirmed_resent = True

    await device.set_dps({"1": False})

    interface.set_dps_confirmed.assert_awaited_once()
    assert device._unconfirmed_resent is False


async def test_coordinator_logs_every_unconfirmed_command(caplog):
    """Repeated identical stalls must each be logged (warning() de-duplicates)."""
    device, interface = make_device(confirm=True)
    interface.set_dps_confirmed.side_effect = CommandNotConfirmed("no status")

    for _ in range(2):
        device._unconfirmed_resent = False
        await device.set_dps({"1": False})
        device._pending_status = {}

    warnings = [r for r in caplog.records if "did not apply it" in r.getMessage()]
    assert len(warnings) == 2
