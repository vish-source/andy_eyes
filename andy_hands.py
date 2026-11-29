
import threading
import time
import ctypes
from ctypes import wintypes

import pyautogui
import pygetwindow as gw


# ---------------- WINDOWS RELATIVE MOUSE INPUT ----------------

ULONG_PTR = wintypes.WPARAM


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", INPUTUNION),
    ]


def relative_mouse_move(dx, dy):
    MOUSEEVENTF_MOVE = 0x0001

    event = INPUT(
        type=0,
        mi=MOUSEINPUT(
            dx, dy, 0,
            MOUSEEVENTF_MOVE,
            0, 0
        )
    )

    user32 = ctypes.WinDLL("user32", use_last_error=True)

    result = user32.SendInput(
        1,
        ctypes.byref(event),
        ctypes.sizeof(INPUT)
    )

    if result != 1:
        raise ctypes.WinError(ctypes.get_last_error())


# ---------------- ANDY'S HANDS ----------------

class AndyHands:

    def __init__(self, safety):
        self.safety = safety
        self.action_lock = threading.Lock()

        # Action duration limits.
        self.max_movement_duration = 5.0
        self.max_key_hold_duration = 3.0
        self.max_mouse_hold_duration = 3.0

        # Camera controls.
        self.max_look_pixels = 80
        self.pixels_per_degree = 10
        self.max_turn_degrees = 90
        self.turn_chunk_pixels = 40

    # ---------------- FOCUS AND SAFETY ----------------

    def rec_room_focused(self):
        """Only allow input when Rec Room is active."""

        try:
            window = gw.getActiveWindow()

            if window is None:
                return False

            return "rec room" in window.title.lower()

        except Exception:
            return False

    def ready(self):
        if self.safety.stopped.is_set():
            return False

        if self.safety.paused.is_set():
            return False

        if not self.rec_room_focused():
            return False

        return True

    def wait_for_duration(self, duration):
        """Wait while continuously checking safety and focus."""

        end_time = time.monotonic() + duration

        while time.monotonic() < end_time:

            if self.safety.stopped.is_set():
                return False

            if self.safety.paused.is_set():
                return False

            if not self.rec_room_focused():
                print("[HANDS] Rec Room lost focus.")
                return False

            time.sleep(0.02)

        return True

    # ---------------- KEYBOARD CONTROLS ----------------

    def hold(self, keys, duration, max_duration=None):
        """Hold one or more keyboard keys safely."""

        if max_duration is None:
            max_duration = self.max_key_hold_duration

        duration = max(
            0.0,
            min(float(duration), max_duration)
        )

        if duration == 0:
            return False

        if not self.action_lock.acquire(blocking=False):
            print("[HANDS] Another action is already running.")
            return False

        pressed = []

        try:
            if not self.ready():
                return False

            for key in keys:

                if not self.safety.key_down(key):
                    return False

                pressed.append(key)

            print(
                f"[HANDS] Holding {', '.join(keys)} "
                f"for {duration:.2f}s"
            )

            return self.wait_for_duration(duration)

        except Exception as error:
            print(f"[HANDS] Keyboard input failed: {error}")
            return False

        finally:
            for key in reversed(pressed):
                try:
                    self.safety.key_up(key)
                except Exception:
                    pass

            self.action_lock.release()

    def hold_key(self, key, duration=0.15):
        """Hold an individual keyboard key."""

        return self.hold(
            [key],
            duration,
            self.max_key_hold_duration
        )

    # ---------------- MOUSE BUTTON CONTROLS ----------------

    def hold_mouse(self, button="left", duration=0.15):
        """Hold a mouse button with automatic release."""

        button = button.lower()

        if button not in ("left", "right", "middle"):
            print("[HANDS] Invalid mouse button.")
            return False

        duration = max(
            0.0,
            min(float(duration), self.max_mouse_hold_duration)
        )

        if duration == 0:
            return False

        if not self.action_lock.acquire(blocking=False):
            print("[HANDS] Another action is already running.")
            return False

        pressed = False

        try:
            if not self.ready():
                return False

            pyautogui.mouseDown(button=button)
            pressed = True

            print(
                f"[HANDS] Holding {button} mouse button "
                f"for {duration:.2f}s"
            )

            return self.wait_for_duration(duration)

        except Exception as error:
            print(f"[HANDS] Mouse button failed: {error}")
            return False

        finally:
            if pressed:
                try:
                    pyautogui.mouseUp(button=button)
                except Exception:
                    pass

            self.action_lock.release()

    def primary_action(self):
        """Tap Rec Room's universal primary action (left mouse click)."""

        return self.hold_mouse("left", 0.15)

    def hold_primary_action(self, duration=0.30):
        """Hold Rec Room's universal primary action when explicitly needed."""

        return self.hold_mouse("left", duration)

    # ---------------- MOVEMENT ----------------

    def move_forward(self, duration=0.5):
        return self.hold(
            ["w"], duration, self.max_movement_duration
        )

    def move_backward(self, duration=0.5):
        return self.hold(
            ["s"], duration, self.max_movement_duration
        )

    def move_left(self, duration=0.5):
        return self.hold(
            ["a"], duration, self.max_movement_duration
        )

    def move_right(self, duration=0.5):
        return self.hold(
            ["d"], duration, self.max_movement_duration
        )

    def sprint_forward(self, duration=0.5):
        return self.hold(
            ["shift", "w"],
            duration,
            self.max_movement_duration
        )

    # ---------------- BASIC ACTIONS ----------------

    def jump(self):
        return self.hold_key("space", 0.15)

    def interact(self):
        """Tap Rec Room's F-key interaction."""

        return self.hold_key("f", 0.15)

    def hold_interact(self, duration=0.5):
        """Hold Rec Room's F-key interaction for a chosen duration."""

        return self.hold_key("f", duration)

    def swap(self):
        # Swap is another contextual F-key interaction.
        return self.interact()

    def drop(self):
        return self.hold_key("x", 0.15)

    def wave_right(self):
        return self.hold_key("e", 0.30)

    def wave_left(self):
        return self.hold_key("q", 0.30)

    # ---------------- CAMERA LOOK ----------------

    def look(self, dx=0, dy=0):

        dx = max(
            -self.max_look_pixels,
            min(int(dx), self.max_look_pixels)
        )

        dy = max(
            -self.max_look_pixels,
            min(int(dy), self.max_look_pixels)
        )

        if not self.ready():
            return False

        if not self.action_lock.acquire(blocking=False):
            print("[HANDS] Another action is already running.")
            return False

        try:
            if not self.ready():
                return False

            relative_mouse_move(dx, dy)

            print(f"[HANDS] Relative look: dx={dx}, dy={dy}")
            return True

        except Exception as error:
            print(f"[HANDS] Mouse input failed: {error}")
            return False

        finally:
            self.action_lock.release()

    # ---------------- DEGREE-BASED TURNING ----------------

    def turn_degrees(self, degrees):

        degrees = max(
            -self.max_turn_degrees,
            min(float(degrees), self.max_turn_degrees)
        )

        if degrees == 0:
            return False

        if not self.ready():
            return False

        if not self.action_lock.acquire(blocking=False):
            print("[HANDS] Another action is already running.")
            return False

        try:
            total_pixels = round(
                degrees * self.pixels_per_degree
            )

            direction = 1 if total_pixels > 0 else -1
            remaining = abs(total_pixels)

            print(
                f"[HANDS] Turning {degrees:g} degrees "
                f"({total_pixels} pixels)"
            )

            while remaining > 0:

                if not self.ready():
                    return False

                chunk = min(
                    remaining,
                    self.turn_chunk_pixels
                )

                relative_mouse_move(
                    direction * chunk,
                    0
                )

                remaining -= chunk
                time.sleep(0.01)

            return True

        except Exception as error:
            print(f"[HANDS] Turning failed: {error}")
            return False

        finally:
            self.action_lock.release()

    def turn_left(self, degrees=45):
        return self.turn_degrees(-degrees)

    def turn_right(self, degrees=45):
        return self.turn_degrees(degrees)

    # ---------------- EMERGENCY RELEASE ----------------

    def release_all(self):
        """Release keyboard and mouse inputs."""

        try:
            self.safety.release_all()
        finally:
            for button in ("left", "right", "middle"):
                try:
                    pyautogui.mouseUp(button=button)
                except Exception:
                    pass

        print("[HANDS] All inputs released.")
