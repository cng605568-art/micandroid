"""The desktop window."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import webbrowser
from typing import Callable

import customtkinter as ctk

from . import usb
from .config import Config
from .controller import Controller
from .dsp import db_to_gain
from .engine import AUDIO_ERROR, AudioOutput, Device
from .paths import bundled_dir
from .protocol import SLOTS
from .server import PhoneServer, local_addresses

log = logging.getLogger(__name__)

# Field-radio palette: olive case, bone lettering, and one lamp colour per effect.
CASE = "#1B201A"
PANEL = "#262D24"
PAD = "#374133"
PAD_HOVER = "#435040"
BONE = "#ECE9DC"
FADED = "#A9B3A0"
INK = "#14180F"
GREEN = "#8BCB3F"
VIOLET = "#BE7BFF"
YELLOW = "#FFC72C"
ORANGE = "#FF8A33"
CYAN = "#6FD3E3"
RED = "#E5383B"

EFFECT_PADS = (
    ("xbox", "Xbox 2009", GREEN),
    ("demon", "Demon", VIOLET),
    ("lag", "Wi-Fi lag", YELLOW),
    ("radio", "Walkie-talkie\nhold", ORANGE),
)
CHOOSE = "Choose a device"
OFF = "Off"
CABLE_URL = "https://vb-audio.com/Cable/"
TICK_MS = 50


def _family() -> str:
    return "Bahnschrift" if sys.platform == "win32" else "DejaVu Sans Condensed"


class Window(ctk.CTk):
    def __init__(
        self,
        config: Config,
        controller: Controller,
        output: AudioOutput,
        server: PhoneServer,
    ):
        super().__init__(fg_color=CASE)
        self.config_file = config
        self.controller = controller
        self.mixer = controller.mixer
        self.output = output
        self.server = server

        self.title("Phone Mic PC")
        self.geometry("1000x660")
        self.minsize(940, 640)
        icon = bundled_dir() / "assets" / "icon.ico"
        if sys.platform == "win32" and icon.is_file():
            self.after(250, lambda: self.iconbitmap(str(icon)))

        family = _family()
        self.font_ip = ctk.CTkFont(family, 46, "bold")
        self.font_pad = ctk.CTkFont(family, 17, "bold")
        self.font_head = ctk.CTkFont(family, 16, "bold")
        self.font_body = ctk.CTkFont(family, 14)
        self.font_small = ctk.CTkFont(family, 13)

        self._devices: list[Device] = []
        self._shown: dict[str, object] = {}
        self._changed = threading.Event()
        self._changed.set()
        self._buffer_ms = 0.0
        self._level = 0.0
        self._ticks = 0
        self._save_job: str | None = None
        self._addresses: list[str] = []

        self.grid_columnconfigure(0, weight=2, uniform="main")
        self.grid_columnconfigure(1, weight=3, uniform="main")
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_settings()
        self._build_pads()

        controller.subscribe(self._changed.set)
        self.protocol("WM_DELETE_WINDOW", self.shutdown)
        self._load_devices(self.output.list_devices())
        self._tick()

    # -- building -----------------------------------------------------------------

    def _label(self, parent, text="", font=None, color=BONE, **options) -> ctk.CTkLabel:
        options.setdefault("anchor", "w")
        options.setdefault("justify", "left")
        return ctk.CTkLabel(
            parent, text=text, font=font or self.font_body, text_color=color, **options
        )

    def _button(self, parent, text: str, command, **options) -> ctk.CTkButton:
        defaults = dict(
            font=self.font_body,
            fg_color=PAD,
            hover_color=PAD_HOVER,
            text_color=BONE,
            corner_radius=6,
            height=34,
        )
        return ctk.CTkButton(parent, text=text, command=command, **{**defaults, **options})

    def _menu(self, parent, command) -> ctk.CTkOptionMenu:
        return ctk.CTkOptionMenu(
            parent,
            command=command,
            values=[OFF],
            font=self.font_body,
            dropdown_font=self.font_body,
            fg_color=PAD,
            button_color=PAD,
            button_hover_color=PAD_HOVER,
            text_color=BONE,
            dropdown_fg_color=PANEL,
            dropdown_hover_color=PAD,
            dropdown_text_color=BONE,
            corner_radius=6,
            height=34,
            dynamic_resizing=False,
        )

    def _build_header(self) -> None:
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=24, pady=(18, 14))
        bar.grid_columnconfigure(1, weight=1)

        self._label(bar, "Type this address into the phone app", color=FADED).grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        self.ip_label = self._label(bar, "", self.font_ip)
        self.ip_label.grid(row=1, column=0, sticky="w")
        self.ip_note = self._label(bar, "", self.font_small, FADED)
        self.ip_note.grid(row=2, column=0, columnspan=2, sticky="w")
        self.usb_note = self._label(bar, "", self.font_small, FADED, anchor="e")
        self.usb_note.grid(row=3, column=0, columnspan=3, sticky="e")
        self.usb_note.grid_remove()

        self.status_label = ctk.CTkLabel(
            bar,
            text="",
            font=self.font_head,
            fg_color=PANEL,
            text_color=FADED,
            corner_radius=17,
            height=34,
        )
        self.status_label.grid(row=1, column=2, sticky="e")
        self.usb_button = self._button(
            bar, "Set up USB cable mode", self._enable_usb, width=180, height=30
        )
        self.usb_button.grid(row=2, column=2, sticky="e")

    def _build_settings(self) -> None:
        panel = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=10)
        panel.grid(row=1, column=0, sticky="nsew", padx=(24, 8), pady=(0, 24))
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(13, weight=1)  # spare height goes below the controls
        inset = dict(padx=18, sticky="ew")

        self._label(panel, "Send audio to", self.font_head).grid(row=0, pady=(14, 4), **inset)
        row = ctk.CTkFrame(panel, fg_color="transparent")
        row.grid(row=1, **inset)
        row.grid_columnconfigure(0, weight=1)
        self.device_menu = self._menu(row, self._pick_device)
        self.device_menu.grid(row=0, column=0, sticky="ew")
        self._button(row, "Refresh", self._refresh_devices, width=74).grid(
            row=0, column=1, padx=(8, 0)
        )
        self.device_note = self._label(
            panel, "", self.font_small, FADED, wraplength=320, height=36
        )
        self.device_note.grid(row=2, pady=(4, 0), **inset)

        self._label(panel, "Hear it yourself", self.font_head).grid(row=3, pady=(10, 4), **inset)
        self.monitor_menu = self._menu(panel, self._pick_monitor)
        self.monitor_menu.grid(row=4, **inset)
        self.voice_check = self._check(panel, "Include my voice", self._toggle_monitor_voice)
        self.voice_check.grid(row=5, pady=(8, 0), **inset)
        if self.config_file["monitor_voice"]:
            self.voice_check.select()
        self.mixer.monitor_voice = self.config_file["monitor_voice"]

        self._slider(panel, 6, "Mic volume", "mic_gain_db", -12, 24)
        self._slider(panel, 8, "Sound volume", "sound_gain_db", -30, 6)

        self.close_check = self._check(
            panel, "Clean mic: only hear me close up", self._toggle_close_only
        )
        self.close_check.grid(row=10, pady=(12, 0), **inset)
        if self.config_file["close_only"]:
            self.close_check.select()
        self.mixer.set_close_only(self.config_file["close_only"])

        health = ctk.CTkFrame(panel, fg_color="transparent")
        health.grid(row=11, pady=(14, 0), **inset)
        health.grid_columnconfigure(1, weight=1)
        self.level_bar = self._bar(health, 0, "Mic level")
        self.buffer_bar = self._bar(health, 1, "Buffer")
        self.health_note = self._label(panel, "", self.font_small, FADED, wraplength=320)
        self.health_note.grid(row=12, pady=(0, 12), **inset)

    def _check(self, parent, text: str, command) -> ctk.CTkCheckBox:
        return ctk.CTkCheckBox(
            parent,
            text=text,
            command=command,
            font=self.font_body,
            text_color=BONE,
            fg_color=GREEN,
            hover_color=PAD_HOVER,
            checkmark_color=INK,
            border_color=FADED,
            border_width=2,
            corner_radius=4,
            checkbox_width=20,
            checkbox_height=20,
        )

    def _bar(self, parent, row: int, name: str) -> ctk.CTkProgressBar:
        self._label(parent, name, self.font_body, FADED, width=74).grid(row=row, column=0)
        bar = ctk.CTkProgressBar(
            parent, height=12, corner_radius=3, fg_color=CASE, progress_color=GREEN
        )
        bar.set(0)
        bar.grid(row=row, column=1, sticky="ew")
        return bar

    def _slider(self, parent, row: int, name: str, key: str, low: int, high: int) -> None:
        head = ctk.CTkFrame(parent, fg_color="transparent")
        head.grid(row=row, padx=18, pady=(12, 0), sticky="ew")
        head.grid_columnconfigure(0, weight=1)
        self._label(head, name).grid(row=0, column=0, sticky="w")
        value = self._label(head, "", color=FADED)
        value.grid(row=0, column=1)

        def apply(db: float) -> None:
            db = round(db)
            value.configure(text=f"{db:+d} dB" if db else "0 dB")
            if key == "mic_gain_db":
                self.mixer.mic_gain = db_to_gain(db)
            else:
                self.mixer.sound_gain = db_to_gain(db)
            if self._save_job is not None:
                self.after_cancel(self._save_job)
            self._save_job = self.after(400, lambda: self.config_file.set(key, float(db)))

        slider = ctk.CTkSlider(
            parent,
            from_=low,
            to=high,
            number_of_steps=high - low,
            command=apply,
            height=18,
            fg_color=CASE,
            progress_color=FADED,
            button_color=BONE,
            button_hover_color="#FFFFFF",
        )
        slider.grid(row=row + 1, padx=14, sticky="ew")
        start = min(high, max(low, self.config_file[key]))
        slider.set(start)
        apply(start)

    def _build_pads(self) -> None:
        side = ctk.CTkFrame(self, fg_color="transparent")
        side.grid(row=1, column=1, sticky="nsew", padx=(8, 24), pady=(0, 24))
        side.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="fx")
        side.grid_rowconfigure((1, 4), weight=1)

        self._heading(side, 0, "Voice effects", (("Play test voice", self._test_voice),))
        self.effect_pads: dict[str, ctk.CTkButton] = {}
        for column, (name, text, _color) in enumerate(EFFECT_PADS):
            command = None if name == "radio" else lambda n=name: self.controller.toggle(n)
            pad = self._button(side, text, command, font=self.font_pad, height=78, corner_radius=8)
            pad.grid(row=1, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
            self.effect_pads[name] = pad
        radio = self.effect_pads["radio"]
        radio.bind("<ButtonPress-1>", lambda _e: self.controller.set("radio", True), add="+")
        radio.bind("<ButtonRelease-1>", lambda _e: self.controller.set("radio", False), add="+")

        self.mute_pad = self._button(
            side,
            "Mute everything",
            lambda: self.controller.toggle("mute"),
            font=self.font_pad,
            height=52,
            corner_radius=8,
            border_width=2,
            border_color=RED,
        )
        self.mute_pad.grid(row=2, column=2, columnspan=2, sticky="ew", padx=(8, 0), pady=(8, 16))

        clean = self._button(
            side,
            "Clean mic",
            lambda: self.controller.toggle("clean"),
            font=self.font_pad,
            height=52,
            corner_radius=8,
            border_width=2,
            border_color=CYAN,
        )
        clean.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 16))
        self.effect_pads["clean"] = clean

        self._heading(
            side,
            3,
            "Soundboard",
            (("Open sounds folder", self._open_sounds), ("Stop sounds", self.controller.stop_sounds)),
        )
        grid = ctk.CTkFrame(side, fg_color="transparent")
        grid.grid(row=4, column=0, columnspan=4, sticky="nsew")
        grid.grid_columnconfigure((0, 1, 2), weight=1, uniform="pads")
        grid.grid_rowconfigure((0, 1), weight=1, uniform="pads")
        self.sound_pads: dict[int, ctk.CTkButton] = {}
        for slot in range(1, SLOTS + 1):
            row, column = divmod(slot - 1, 3)
            pad = self._button(
                grid,
                "",
                lambda s=slot: self.controller.play(s),
                font=self.font_pad,
                height=84,
                corner_radius=8,
                text_color_disabled="#7E8976",
            )
            pad.grid(
                row=row,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 8, 0),
                pady=(0 if row == 0 else 8, 0),
            )
            self.sound_pads[slot] = pad
        self.sound_note = self._label(side, "", self.font_small, YELLOW, wraplength=520)
        self.sound_note.grid(row=5, column=0, columnspan=4, sticky="ew")
        self.sound_note.grid_remove()

    def _heading(
        self, parent, row: int, text: str, actions: tuple[tuple[str, Callable], ...]
    ) -> None:
        head = ctk.CTkFrame(parent, fg_color="transparent")
        head.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(0, 8))
        head.grid_columnconfigure(0, weight=1)
        self._label(head, text, self.font_head).grid(row=0, column=0, sticky="w")
        for column, (name, command) in enumerate(actions, start=1):
            self._button(head, name, command, width=40, height=30).grid(
                row=0, column=column, padx=(8, 0)
            )

    # -- devices --------------------------------------------------------------------

    def _load_devices(self, devices: list[Device]) -> None:
        """Fill both menus and reopen what was used last time."""
        self._devices = devices
        names = [d.name for d in devices]
        self.device_menu.configure(values=names or [CHOOSE])
        self.monitor_menu.configure(values=[OFF] + names)

        wanted = self.config_file["output_device"]
        device = self._device(wanted) or (None if wanted else self.output.find_cable(devices))
        self.device_menu.set(device.name if device else wanted or CHOOSE)
        self.output.select(device)

        monitor = self._device(self.config_file["monitor_device"])
        if monitor is not None and device is not None and monitor.name == device.name:
            monitor = None
        self.monitor_menu.set(monitor.name if monitor else OFF)
        self.output.select_monitor(monitor)
        self._show_device_note()

    def _device(self, name: str) -> Device | None:
        return next((d for d in self._devices if d.name == name), None)

    def _pick_device(self, name: str) -> None:
        device = self._device(name)
        if device is None:
            return
        self.config_file.set("output_device", name)
        self.output.select(device)
        if self.monitor_menu.get() == name:
            self.monitor_menu.set(OFF)
            self._pick_monitor(OFF)
        self._show_device_note()

    def _pick_monitor(self, name: str) -> None:
        if name != OFF and name == self.device_menu.get():
            # Both streams on one device would only play everything twice.
            self.monitor_menu.set(OFF)
            name = OFF
        self.config_file.set("monitor_device", "" if name == OFF else name)
        self.output.select_monitor(self._device(name))
        self._show_device_note()

    def _refresh_devices(self) -> None:
        self._load_devices(self.output.rescan())

    def _show_device_note(self) -> None:
        text, color = "In Discord or OBS, choose CABLE Output as the microphone.", FADED
        cable = self.output.find_cable(self._devices)
        wanted = self.config_file["output_device"]
        if AUDIO_ERROR:
            text, color = f"Audio is unavailable: {AUDIO_ERROR}", YELLOW
        elif self.output.error:
            text, color = f"This device would not open: {self.output.error}", YELLOW
        elif self.output.monitor_error:
            text, color = f"The listening device would not open: {self.output.monitor_error}", YELLOW
        elif self.output.device is None and wanted:
            text, color = "This device is unplugged. Plug it in and press Refresh.", YELLOW
        elif cable is None:
            text = "VB-Cable is not installed. Click here to get it, then press Refresh."
            color = YELLOW
        elif self.output.device is not None and self.output.device != cable:
            text = "Other apps only hear you when this is set to CABLE Input."
            color = YELLOW
        self.device_note.configure(text=text, text_color=color)
        if cable is None and not AUDIO_ERROR:
            self.device_note.configure(cursor="hand2")
            self.device_note.bind("<Button-1>", lambda _e: webbrowser.open(CABLE_URL))
        else:
            self.device_note.configure(cursor="")
            self.device_note.unbind("<Button-1>")

    def _toggle_monitor_voice(self) -> None:
        on = bool(self.voice_check.get())
        self.mixer.monitor_voice = on
        self.config_file.set("monitor_voice", on)

    def _toggle_close_only(self) -> None:
        on = bool(self.close_check.get())
        self.mixer.set_close_only(on)
        self.config_file.set("close_only", on)

    # -- actions --------------------------------------------------------------------

    def _test_voice(self) -> None:
        self.mixer.play_test_voice()

    def _open_sounds(self) -> None:
        folder = self.controller.board.folder
        self.controller.board.prepare(create_defaults=False)
        if sys.platform == "win32":
            os.startfile(folder)  # noqa: S606 - our own folder
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])

    def _enable_usb(self) -> None:
        self.usb_button.configure(state="disabled", text="Looking for the phone")
        self.usb_note.grid_remove()
        result: list[tuple[bool, str]] = []

        def work() -> None:
            result.append(usb.enable())

        def check() -> None:
            if not result:
                self.after(100, check)
                return
            worked, message = result[0]
            self.usb_button.configure(state="normal", text="Set up USB cable mode")
            self.usb_note.configure(text=message, text_color=GREEN if worked else YELLOW)
            self.usb_note.grid()

        threading.Thread(target=work, name="adb", daemon=True).start()
        check()

    # -- live updates -----------------------------------------------------------------

    def _show(self, key: str, value, apply: Callable) -> None:
        """Redraw only what changed; widget redraws are the expensive part."""
        if self._shown.get(key) != value:
            self._shown[key] = value
            apply(value)

    def _tick(self) -> None:
        try:
            if self._changed.is_set():
                self._changed.clear()
                self._draw_pads()
            self._draw_status()
            if self._ticks % 60 == 0:
                self._draw_address()
                self._revive_output()
                if self.server.error:
                    self.server.start()
        except Exception:
            log.exception("Updating the window failed")
        self._ticks += 1
        self.after(TICK_MS, self._tick)

    def _draw_address(self) -> None:
        addresses = local_addresses()
        if addresses == self._addresses and "ip" in self._shown:
            return
        self._addresses = addresses
        self._show("ip", addresses[0] if addresses else "No network", self._set_ip)
        if len(addresses) > 1:
            note = "If that one does not connect, try " + " or ".join(addresses[1:4])
        elif addresses:
            note = "Phone and PC must be on the same Wi-Fi. For USB, use 127.0.0.1."
        else:
            note = "Connect this PC to your Wi-Fi or router, or use a USB cable."
        self.ip_note.configure(text=note)

    def _set_ip(self, text: str) -> None:
        self.ip_label.configure(text=text)

    def _revive_output(self) -> None:
        """Reopen the output if Windows took the device away."""
        if self._ticks and self.output.device is not None and not self.output.running:
            if not self.output.error:
                self._load_devices(self.output.rescan())

    def _draw_status(self) -> None:
        status = self.server.status
        if self.server.error:
            state = (self.server.error, YELLOW, INK)
        elif status.connected:
            link = "USB" if status.via_usb else "Wi-Fi"
            state = (f"{status.device} connected over {link}", GREEN, INK)
        else:
            state = ("Waiting for the phone", PANEL, FADED)
        self._show(
            "status",
            state,
            lambda s: self.status_label.configure(
                text=f"  {s[0]}  ", fg_color=s[1], text_color=s[2]
            ),
        )

        level = self.mixer.mic_level
        shown = max(0.0, 1.0 + 20.0 * _log10(level) / 60.0) if level > 0 else 0.0
        self._level = max(shown, self._level - 0.06)
        self._show("level", round(self._level, 2), self.level_bar.set)
        # An empty bar would still draw a small stub, so hide it in the track colour.
        self._show(
            "level_color",
            GREEN if self._level >= 0.01 else CASE,
            lambda c: self.level_bar.configure(progress_color=c),
        )

        receiving = self.server.receiving
        fill = self.mixer.mic.fill_ms if receiving else 0.0
        self._buffer_ms += 0.2 * (fill - self._buffer_ms)
        milliseconds = round(self._buffer_ms)
        self._show("buffer", min(1.0, milliseconds / 75), self.buffer_bar.set)
        self._show(
            "buffer_color",
            CASE if not milliseconds else GREEN if 12 <= milliseconds <= 60 else YELLOW,
            lambda c: self.buffer_bar.configure(progress_color=c),
        )
        if self._ticks % 5 == 0:
            if not status.connected:
                text = "Connect the phone to see the buffer."
            elif not receiving:
                text = "Connected, but no audio is arriving. Check the Windows firewall."
            else:
                text = f"{milliseconds} ms buffered, {self.server.loss_percent:.1f}% lost"
                if self.output.running:
                    text += f", {self.output.latency_ms:.0f} ms output"
            self._show("health", text, lambda t: self.health_note.configure(text=t))

        self._show(
            "clean_name",
            "Clean mic with DeepFilterNet" if self.mixer.deep_filter_on else "Clean mic",
            lambda t: self.effect_pads["clean"].configure(text=t),
        )

        playing = self.mixer.playing
        for slot, pad in self.sound_pads.items():
            self._show(
                f"playing{slot}",
                slot in playing,
                lambda on, p=pad: p.configure(
                    fg_color=BONE if on else PAD,
                    hover_color="#FFFFFF" if on else PAD_HOVER,
                    text_color=INK if on else BONE,
                ),
            )

    def _draw_pads(self) -> None:
        switches = self.controller.switches()
        for name, color in [("clean", CYAN)] + [(n, c) for n, _text, c in EFFECT_PADS]:
            self._show(
                name,
                switches[name],
                lambda on, n=name, c=color: self.effect_pads[n].configure(
                    fg_color=c if on else PAD,
                    hover_color=c if on else PAD_HOVER,
                    text_color=INK if on else BONE,
                ),
            )
        muted = switches["mute"]
        self._show(
            "mute",
            muted,
            lambda on: self.mute_pad.configure(
                text="Muted" if on else "Mute everything",
                fg_color=RED if on else PAD,
                hover_color="#C92F32" if on else PAD_HOVER,
                text_color="#FFFFFF" if on else BONE,
            ),
        )
        sounds = self.controller.board.sounds
        for slot, pad in self.sound_pads.items():
            sound = sounds.get(slot)
            ready = sound is not None and sound.samples is not None and not muted
            text = _shorten(sound.name) if sound else "Empty"
            self._show(
                f"sound{slot}",
                (text, ready),
                lambda s, p=pad: p.configure(text=s[0], state="normal" if s[1] else "disabled"),
            )
        broken = [s for s in sounds.values() if s.samples is None]
        if broken:
            names = ", ".join(s.path.name for s in broken)
            self.sound_note.configure(text=f"Could not read {names}. Save it again as a WAV file.")
            self.sound_note.grid()
        else:
            self.sound_note.grid_remove()

    def shutdown(self) -> None:
        self.controller.stop()
        self.server.stop()
        self.output.close()
        self.config_file.save()
        self.destroy()


def _log10(value: float) -> float:
    from math import log10

    return log10(max(value, 1e-6))


def _shorten(name: str, limit: int = 34) -> str:
    """Two lines at most, so a long file name cannot stretch the grid."""
    if len(name) > limit:
        name = name[: limit - 1].rstrip() + "…"
    if len(name) <= 17:
        return name
    middle = name.rfind(" ", 0, 18)
    if middle < 4:
        middle = 17
    return name[:middle].rstrip() + "\n" + name[middle:].lstrip()
