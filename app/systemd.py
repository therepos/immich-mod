"""Minimal systemd control over the host's system D-Bus."""
import os

from jeepney import DBusAddress, new_method_call
from jeepney.io.blocking import open_dbus_connection
from jeepney.wrappers import unwrap_msg

BUS = os.environ.get("DBUS_BUS", "SYSTEM").upper()
_NAME = "org.freedesktop.systemd1"
_MANAGER = DBusAddress("/org/freedesktop/systemd1", bus_name=_NAME, interface=_NAME + ".Manager")


def _manager(conn, method, signature, args):
    return unwrap_msg(conn.send_and_get_reply(new_method_call(_MANAGER, method, signature, args)))


def _prop(conn, path, name):
    props = DBusAddress(path, bus_name=_NAME, interface="org.freedesktop.DBus.Properties")
    (value,) = unwrap_msg(conn.send_and_get_reply(
        new_method_call(props, "Get", "ss", (_NAME + ".Unit", name))))
    return value[1]


class Units:
    """What the router needs from systemd. Tests pass a stand-in with the same methods."""

    def state(self, unit):
        """'missing' when the unit does not exist, else its ActiveState (active, inactive, ...)."""
        with open_dbus_connection(bus=BUS) as conn:
            (path,) = _manager(conn, "LoadUnit", "s", (unit,))
            if _prop(conn, path, "LoadState") == "not-found":
                return "missing"
            return _prop(conn, path, "ActiveState")

    def stop(self, unit):
        with open_dbus_connection(bus=BUS) as conn:
            _manager(conn, "StopUnit", "ss", (unit, "replace"))

    def start(self, unit):
        with open_dbus_connection(bus=BUS) as conn:
            _manager(conn, "StartUnit", "ss", (unit, "replace"))
