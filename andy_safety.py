
import threading
from pynput import keyboard
import pyautogui


class AndySafety:
    def __init__(self):
        self.paused = threading.Event()
        self.stopped = threading.Event()

        self.held_keys = set()
        self.lock = threading.RLock()
        self.listener = None

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.02

    def key_down(self, key):
        with self.lock:
            if self.stopped.is_set() or self.paused.is_set():
                return False

            pyautogui.keyDown(key)
            self.held_keys.add(key)
            return True

    def key_up(self, key):
        with self.lock:
            try:
                pyautogui.keyUp(key)
            finally:
                self.held_keys.discard(key)

    def release_all(self):
        with self.lock:
            for key in list(self.held_keys):
                try:
                    pyautogui.keyUp(key)
                except Exception:
                    pass

            self.held_keys.clear()

            for button in ("left", "right", "middle"):
                try:
                    pyautogui.mouseUp(button=button)
                except Exception:
                    pass

    def toggle_pause(self):
        if self.stopped.is_set():
            return

        if self.paused.is_set():
            self.paused.clear()
            print("\n[SAFETY] Andy resumed.")
        else:
            self.paused.set()
            self.release_all()
            print("\n[SAFETY] Andy paused. All keys released.")

    def emergency_stop(self):
        if not self.stopped.is_set():
            self.stopped.set()
            self.release_all()
            print("\n[EMERGENCY] ANDY STOPPED. ALL INPUTS RELEASED.")

    def start(self):
        self.listener = keyboard.GlobalHotKeys({
            "<ctrl>+<alt>+<f9>": self.toggle_pause,
            "<ctrl>+<alt>+<f10>": self.emergency_stop
        })

        self.listener.start()
        print("[SAFETY] Global safety controls active.")

    def shutdown(self):
        if not self.stopped.is_set():
            self.stopped.set()
            self.release_all()
            print("\n[SAFETY] Controller shut down. All inputs released.")

        if self.listener:
            self.listener.stop()
