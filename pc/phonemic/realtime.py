"""Asks the system to run this app on time."""

from __future__ import annotations

import logging
import sys

log = logging.getLogger(__name__)
_done = False


def prepare() -> None:
    """Fine timers and a high priority, also while the window is minimized.

    Audio moves in 10 ms blocks and DeepFilterNet naps for 2 ms at a time, but
    Windows rounds every nap up to about 15 ms unless it is asked not to.
    Windows 11 also forgets that request while an app's window is hidden, for
    example behind a game, unless the app opts out. Safe to call repeatedly.
    """
    global _done
    if _done:
        return
    _done = True
    if sys.platform != "win32":
        return

    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    ctypes.windll.winmm.timeBeginPeriod(1)

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetProcessInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    process = kernel.GetCurrentProcess()
    # A game may use the whole CPU. Audio needs little, but needs it on time.
    high_priority = 0x80
    if not kernel.SetPriorityClass(process, high_priority):
        log.warning("Could not raise the priority: error %d", ctypes.get_last_error())

    execution_speed, ignore_timer_resolution = 0x1, 0x4
    process_power_throttling = 4
    # Control both, and switch both off. Before Windows 11 the second is unknown.
    for mask in (execution_speed | ignore_timer_resolution, execution_speed):
        wish = PowerThrottling(1, mask, 0)
        if kernel.SetProcessInformation(
            process, process_power_throttling, ctypes.byref(wish), ctypes.sizeof(wish)
        ):
            return
    log.info("Power throttling could not be changed: error %d", ctypes.get_last_error())
