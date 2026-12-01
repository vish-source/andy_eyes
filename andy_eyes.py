import math
import sys
import os
import base64
import re
import io
import queue
import threading
import msvcrt
import time
import json
from pathlib import Path
from andy_safety import AndySafety
from andy_hands import AndyHands
import mss
import pygetwindow as gw
import requests
from PIL import Image
from pynput import keyboard
from andy_memory import AndyMemory
import pytesseract
from pytesseract import Output
from PIL import ImageOps, ImageEnhance, ImageFilter, ImageChops, ImageStat
from andy_tracker import AndyTracker
memory = None

# ============================================================
# ANDY EMBODIED AI v0.3
# Separate vision and reasoning models
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Users\visha\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
)

VISION_MODEL = "qwen2.5vl:3b"
BRAIN_MODEL = "qwen2.5:7b"

WINDOW_TITLE = "Rec Room"

# Edit this list to recognize additional right-side prompts as a
# universal left-click / primary action. Use lowercase whole words.
PRIMARY_ACTION_WORDS = [
    "interact",
    "click",
    "shoot",
    "use",
    "activate",
    "press",
    "select",
    "drink",
    "swing",
    "throw",
    "exit",
]

# Edit this list for words shown in Rec Room's middle-screen interaction hint.
# Every recognized word maps to F; Andy chooses tap or hold based on context.
INTERACTION_WORDS = [
    "interact",
    "swap",
    "open",
    "activate",
    "push button",
    "room-i-verse",
    "sit",
    "grab",
    "return",
    "select",
    "go to",
]

VISION_TIMEOUT = 240
BRAIN_TIMEOUT = 120

MAX_HISTORY = 16
MAX_NOTES = 20

tracker = None
tracking_thread = None
tracking_stop_event = threading.Event()
tracking_lock = threading.Lock()
latest_tracking = None

messages = queue.Queue()
history = []
notes = []
autonomy_stop_event = threading.Event()
autonomy_thread = None

# Keep the first autonomy runs short and supervised.
MAX_AUTONOMOUS_ACTIONS = 20

last_observation = "Andy has not looked at the room yet."
last_observation_time = None
last_observation_error = None

# Exact dimensions of the most recent screenshot sent to the vision model.
latest_vision_size = (1280, 720)
latest_frame_signature = None
consecutive_stalled_forward = 0

# Latest OCR from the same screenshot as the current visual observation.
# Interaction actions are authorized only by these explicit UI prompts.
latest_ui_ocr_data = {
    "middle_ui": "",
    "right_ui": "",
    "available_interactions": [],
    "available_actions": [],
    "holding_confirmed": False,
}

# Most recent evidence-based assessment of an interaction's game-state result.
latest_action_result = "No interaction result has been verified yet."
latest_operator_instruction = ""

safety = None
hands = None

stop_event = threading.Event()
pause_event = threading.Event()

print_lock = threading.RLock()
terminal_input_buffer = ""
terminal_prompt_active = False

def enable_terminal_vt():
    """Enable ANSI cursor control in a Windows console when supported."""
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass

def _draw_terminal_prompt():
    if terminal_prompt_active:
        sys.stdout.write("\r\x1b[2K[YOU]: " + terminal_input_buffer)
        sys.stdout.flush()

def say(message):
    with print_lock:
        if terminal_prompt_active:
            sys.stdout.write("\r\x1b[2K")
        sys.stdout.write(str(message) + "\n")
        if terminal_prompt_active:
            _draw_terminal_prompt()
        sys.stdout.flush()

def tracking_summary():
    with tracking_lock:
        result = latest_tracking.copy() if latest_tracking else None

    if result is None:
        return "No object currently selected."

    age = time.time() - result["timestamp"]

    status = "TRACKING" if result["valid"] else "LOST"

    return (
        f"Target: {result['name']} | "
        f"Status: {status} | "
        f"Center: {result['center']} | "
        f"BBox: {result['bbox']} | "
        f"Confidence: {result['confidence']:.3f} | "
        f"Method: {result['mode']} | "
        f"Update age: {age:.2f}s"
    )

def get_current_observation():
    if last_observation_time is None:
        freshness = (
            "[OBSERVATION FRESHNESS]\n"
            "No successful visual observation has been recorded yet. "
            "You cannot describe the current room from visual evidence.\n"
        )
        if last_observation_error:
            freshness += (
                "The most recent observation attempt FAILED, and there is "
                "no older successful visual observation to fall back on.\n"
            )
    else:
        age = max(0.0, time.time() - last_observation_time)
        freshness = (
            "[OBSERVATION FRESHNESS]\n"
            f"Last successful visual observation: {age:.1f} seconds ago.\n"
        )
        if last_observation_error:
            freshness += (
                "The most recent observation attempt FAILED. "
                "The visual description below is older context, not a view "
                "of the current screen. Be transparent about this and do not "
                "claim that it describes what is visible now.\n"
            )
        elif age > 30:
            freshness += (
                "This observation is stale. It may no longer match the "
                "current screen; do not present it as current.\n"
            )
        else:
            freshness += (
                "This is the latest successful visual observation, but "
                "the scene may have changed since it was captured.\n"
            )

    with tracking_lock:
        result = latest_tracking.copy() if latest_tracking else None

    if result is None:
        return freshness + last_observation

    frame_size = result.get("frame_size")

    if not frame_size:
        return freshness + last_observation

    frame_width, frame_height = frame_size

    if frame_width <= 0 or frame_height <= 0:
        return freshness + last_observation

    x, y, width, height = result["bbox"]

    # Convert tracker coordinates to 1280x720 reference coordinates.
    scale_x = 1280 / frame_width
    scale_y = 720 / frame_height

    bbox = [
        round(x * scale_x),
        round(y * scale_y),
        round((x + width) * scale_x),
        round((y + height) * scale_y)
    ]

    center = [
        round((x + width / 2) * scale_x),
        round((y + height / 2) * scale_y)
    ]

    status = "CONFIRMED TRACKING" if result["valid"] else "LOST"

    tracker_observation = f"""
[LIVE OBJECT TRACKER]
Target: {result['name']}
Status: {status}
Last tracked center: {center}
Last tracked bbox: {bbox}
Confidence: {result['confidence']:.3f}
Tracking method: {result['mode']}
Coordinate reference: 1280x720

TRACKER RELIABILITY:
- This target was explicitly selected by the operator.
- When status is CONFIRMED TRACKING, its position is tracker-confirmed.
- When status is LOST, the coordinates are only its last confirmed location.
- Do not treat a LOST position as the object's current position.
- Do not assume the tracked object is interactable.
- Use Qwen for scene context, but prefer confirmed tracker coordinates
  for this selected target.
"""

    return freshness + last_observation + "\n" + tracker_observation


def tracking_loop():
    global latest_tracking

    while not tracking_stop_event.is_set() and not stop_event.is_set():
        try:
            result = tracker.track()

            if result is not None:
                with tracking_lock:
                    latest_tracking = {
                        **result,
                        "timestamp": time.time()
                    }

        except Exception as error:
            say(f"[TRACKING ERROR] {error}")
            break

        time.sleep(0.08)


# ============================================================
# SAFETY CONTROLLER
# ============================================================


def initialize_controller():
    global safety, hands, stop_event, pause_event, memory

    memory = AndyMemory(room_id="dorm_room")

    safety = AndySafety()
    hands = AndyHands(safety)

    stop_event = safety.stopped
    pause_event = safety.paused

    safety.start()

    say("[HANDS] Movement and interaction controls connected.")
    say("[SAFETY] Independent emergency controls active.")
    say("[MEMORY] Session and long-term memory connected.")
    say(f"[MEMORY] Current room: {memory.room_id}")


# ============================================================
# TERMINAL INPUT
# ============================================================

def terminal_listener():
    global terminal_input_buffer, terminal_prompt_active

    enable_terminal_vt()
    say("[CHAT] Andy is listening.")
    say("[CHAT] Type a message and press ENTER. Backspace edits the line.")

    with print_lock:
        terminal_prompt_active = True
        _draw_terminal_prompt()

    while not stop_event.is_set():
        if not msvcrt.kbhit():
            time.sleep(0.03)
            continue

        char = msvcrt.getwch()

        if char in ("\r", "\n"):
            with print_lock:
                submitted = terminal_input_buffer.strip()
                terminal_input_buffer = ""
                sys.stdout.write("\r\x1b[2K")
                if submitted:
                    sys.stdout.write(f"[YOU]: {submitted}\n")
                    messages.put(submitted)
                _draw_terminal_prompt()
                sys.stdout.flush()
            continue

        if char == "\x03":
            stop_event.set()
            break

        if char in ("\b", "\x7f"):
            with print_lock:
                terminal_input_buffer = terminal_input_buffer[:-1]
                _draw_terminal_prompt()
            continue

        if char in ("\x00", "\xe0"):
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue

        if char.isprintable():
            with print_lock:
                terminal_input_buffer += char
                _draw_terminal_prompt()

# ============================================================
# REC ROOM SCREEN CAPTURE
# ============================================================

def capture_rec_room():
    windows = gw.getWindowsWithTitle(WINDOW_TITLE)

    if not windows:
        raise RuntimeError("Rec Room window was not found.")

    window = windows[0]

    if window.isMinimized:
        raise RuntimeError("Rec Room is minimized.")

    with mss.MSS() as screen:
        monitor = screen.monitors[0]

        left = max(window.left, monitor["left"])
        top = max(window.top, monitor["top"])
        right = min(
            window.left + window.width,
            monitor["left"] + monitor["width"]
        )
        bottom = min(
            window.top + window.height,
            monitor["top"] + monitor["height"]
        )

        width = right - left
        height = bottom - top

        if width <= 0 or height <= 0:
            raise RuntimeError("Rec Room window is outside the screen.")

        screenshot = screen.grab({
            "left": left,
            "top": top,
            "width": width,
            "height": height
        })

        image = Image.frombytes(
            "RGB",
            screenshot.size,
            screenshot.rgb
        )

    # Keep a copy for optional local debugging, but never let a debug-file
    # path or permission problem prevent the actual screenshot from being used.
    original_size = image.size
    original_image = image.copy()

    # Reduce image size to make CPU vision faster.
    image.thumbnail((1280, 720))

    try:
        debug_dir = Path(__file__).resolve().parent / "debug_captures"
        debug_dir.mkdir(parents=True, exist_ok=True)

        original_path = debug_dir / "rec_room_capture_original.png"
        original_image.save(original_path, format="PNG")

        processed_path = debug_dir / "rec_room_capture_used.jpg"
        image.save(processed_path, format="JPEG", quality=90)

        say(f"[CAPTURE] Saved screenshots to: {debug_dir}")
    except Exception as error:
        say(f"[CAPTURE] Debug screenshot saving skipped: {error}")

    say(
        f"[CAPTURE] Original: {original_size[0]}x{original_size[1]} | "
        f"Vision/OCR: {image.width}x{image.height}"
    )

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ============================================================
# OLLAMA REQUESTS
# ============================================================

def ollama_chat(model, chat_messages, timeout, options=None, response_format=None):
    payload = {
        "model": model,
        "messages": chat_messages,
        "stream": False,
        "keep_alive": "5m"
    }

    if options is not None:
        payload["options"] = options

    # Ollama's constrained JSON mode prevents extra prose or multiple
    # concatenated objects from breaking downstream decision parsing.
    if response_format is not None:
        payload["format"] = response_format

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=(10, timeout)
    )

    response.raise_for_status()

    data = response.json()
    return data["message"]["content"].strip()


# ============================================================
# ANDY'S EYES
# ============================================================


def remember_observed_objects(vision_data):
    """
    Save objects already identified by the vision response.

    V2 removes the second LLM request previously used only to re-extract
    objects from the vision model's own JSON output. The visual model remains
    the source of object descriptions; low-confidence or explicitly invisible
    items are not added to persistent memory.
    """
    if memory is None or not isinstance(vision_data, dict):
        return

    observed = []
    for category in ("objects", "landmarks"):
        items = vision_data.get(category, [])
        if not isinstance(items, list):
            continue

        for item in items:
            if not isinstance(item, dict):
                continue

            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            if item.get("visible") is False:
                continue

            confidence = item.get("confidence")
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or confidence < 0.60
            ):
                continue

            details = item.get("details", "")
            if not isinstance(details, str):
                details = ""

            observed.append((name.strip(), details.strip()))

    # Avoid saving the same named item twice when it appears in both arrays.
    unique = {}
    for name, details in observed:
        key = name.casefold()
        if key not in unique or (not unique[key][1] and details):
            unique[key] = (name, details)

    saved_items = list(unique.values())[:15]
    for name, details in saved_items:
        memory.add_interesting_object(name, details)

    if saved_items:
        say(f"[MEMORY] Saved {len(saved_items)} visible objects/landmarks from the vision response (no extra model call).")


def clean_ocr_text(text):
    """Remove OCR noise and duplicate UI text."""

    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Remove common misread mouse/controller symbols.
        line = re.sub(r"[€£$©®™]+", "", line)
        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            continue

        # Remove duplicate lines.
        if line.casefold() not in {
            existing.casefold() for existing in cleaned_lines
        }:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def parse_rec_room_actions(interaction_text, held_text):
    """Convert OCR text into structured Rec Room actions."""

    interaction = interaction_text.upper()
    held = held_text.upper()

    available_interactions = []
    available_actions = []

    # Editable middle-screen word bank. Every recognized prompt maps to F.
    interaction_matches = []
    for word in INTERACTION_WORDS:
        word = word.strip()
        if word and re.search(rf"\b{re.escape(word)}\b", interaction, re.IGNORECASE):
            interaction_matches.append(word)

    for word in interaction_matches:
        available_interactions.append(f"interact (F; prompt: {word})")

    # Editable word bank: only match complete words in the right-side
    # hint region, not ordinary text elsewhere on the screen.
    primary_matches = []
    for word in PRIMARY_ACTION_WORDS:
        word = word.strip()
        if word and re.search(rf"\b{re.escape(word)}\b", held, re.IGNORECASE):
            primary_matches.append(word)

    for word in primary_matches:
        available_actions.append(f"primary_action (prompt: {word})")

    # THROW uses the highlighted left mouse button.
    if re.search(r"\bTHROW\b", held):
        available_actions.append("throw (primary_action / left click)")

    # DROP remains the X-key action.
    if re.search(r"\bDROP\b", held):
        available_actions.append("drop (X)")

    holding_confirmed = any(
        action.startswith(("drop", "throw"))
        for action in available_actions
    )

    return {
        "available_interactions": available_interactions,
        "available_actions": available_actions,
        "holding_confirmed": holding_confirmed
    }


def interaction_authorization(action, decision, reason):
    """Enforce prompt-specific authorization for every interaction control."""
    ui = latest_ui_ocr_data or {}
    middle_prompts = ui.get("available_interactions", [])
    side_prompts = ui.get("available_actions", [])
    right_text = ui.get("right_ui", "")

    has_middle_prompt = bool(middle_prompts)
    has_side_prompt = bool(side_prompts)
    drink_prompt = bool(re.search(r"\bDRINK\b", right_text, re.IGNORECASE))
    drink_intent = bool(
        re.search(r"\b(drink|drinking|sip|beverage)\b", reason, re.IGNORECASE)
    )

    interaction_actions = {
        "interact", "hold_interact",
        "primary_action", "hold_primary_action",
        "throw", "drop",
    }

    if action not in interaction_actions:
        return action, decision

    # DRINK is a right-side primary action: hold left mouse, never F.
    # Require explicit drinking intent so the hint cannot trigger on its own.
    if drink_prompt and drink_intent and action in {
        "interact", "hold_interact", "primary_action", "hold_primary_action"
    }:
        decision["duration"] = 1.5
        decision.pop("dx", None)
        decision.pop("dy", None)
        decision.pop("degrees", None)
        say("[ACTION GUARD] Drinking intent and DRINK prompt confirmed: enforcing left-click hold for 1.5 seconds.")
        return "hold_primary_action", decision

    if action in {"interact", "hold_interact"} and not has_middle_prompt:
        raise ValueError(
            "F-key interaction rejected: no recognized interaction prompt in the middle UI."
        )

    if action in {"primary_action", "hold_primary_action", "throw", "drop"} and not has_side_prompt:
        raise ValueError(
            "Primary/held-object action rejected: no recognized action prompt in the right-side UI."
        )

    if action in {"primary_action", "hold_primary_action"} and drink_prompt:
        raise ValueError(
            "Left-click rejected: DRINK is visible but Andy did not state a drinking intent."
        )

    if action == "throw" and not re.search(r"\bTHROW\b", right_text, re.IGNORECASE):
        raise ValueError("Throw rejected: no THROW prompt is visible in the right-side UI.")

    # DROP [X] is checked independently and remains valid even when DRINK
    # or another primary-action prompt is also present in the right-side UI.
    if action == "drop" and not re.search(r"\bDROP\b", right_text, re.IGNORECASE):
        raise ValueError("Drop rejected: no DROP prompt is visible in the right-side UI.")

    return action, decision


def read_rec_room_ui(screenshot):
    """Read Rec Room UI hints, with extra processing for faint floating text."""

    try:
        width, height = screenshot.size

        # Original monitor resolution.
        reference_width = 2560
        reference_height = 1600

        def scale_x(value):
            return round(value * width / reference_width)

        def scale_y(value):
            return round(value * height / reference_height)

        # Measured bounds of the full right-side object help menu.
        held_region = screenshot.crop((
            scale_x(2205),
            scale_y(866),
            scale_x(2490),
            scale_y(1177)
        ))

        # Middle-screen interaction hint. The F badge is to the LEFT of
        # the floating action word (e.g. GRAB), which has no solid background.
        interaction_region = screenshot.crop((
            scale_x(1169),
            scale_y(900),
            scale_x(1393),
            scale_y(1060)
        ))

        def recognize(region, enhance_faint_text=False):
            # Enlarge the small UI text before preprocessing.
            enlarged = region.resize(
                (region.width * 5, region.height * 5),
                Image.Resampling.LANCZOS
            )

            gray = ImageOps.grayscale(enlarged)
            gray = ImageOps.autocontrast(gray, cutoff=1)

            # Keep the original recognition path for the right-side menu.
            if not enhance_faint_text:
                standard = ImageEnhance.Contrast(gray).enhance(2.0)
                standard = ImageEnhance.Sharpness(standard).enhance(2.0)
                result_6 = pytesseract.image_to_string(
                    standard, lang="eng", config="--oem 3 --psm 6"
                )
                result_11 = pytesseract.image_to_string(
                    standard, lang="eng", config="--oem 3 --psm 11"
                )
                return [result_6.strip(), result_11.strip()]

            # Floating white interaction words can be only slightly brighter
            # than the object label behind them. Try several independent
            # renderings so one poor threshold does not decide the result.
            standard = ImageEnhance.Contrast(gray).enhance(2.5)
            standard = ImageEnhance.Sharpness(standard).enhance(2.5)

            # Local-detail image: suppress slowly changing background
            # brightness while retaining small, brighter letter strokes.
            background = gray.filter(ImageFilter.GaussianBlur(radius=12))
            local_detail = ImageChops.subtract(gray, background, offset=128)
            local_detail = ImageOps.autocontrast(local_detail, cutoff=1)
            local_detail = ImageEnhance.Contrast(local_detail).enhance(1.8)

            # Threshold variants help separate faint white lettering from
            # the label, while the non-thresholded variants remain available.
            threshold_images = []
            for threshold in (145, 165, 185):
                threshold_images.append(
                    gray.point(
                        lambda pixel, cutoff=threshold: 255 if pixel >= cutoff else 0
                    )
                )

            attempts = []
            for candidate in (standard, local_detail, *threshold_images):
                attempts.append(
                    pytesseract.image_to_string(
                        candidate, lang="eng", config="--oem 3 --psm 6"
                    ).strip()
                )
                attempts.append(
                    pytesseract.image_to_string(
                        candidate, lang="eng", config="--oem 3 --psm 11"
                    ).strip()
                )

            # The prompt is usually a short single line. PSM 7 can help when
            # PSM 6/11 split the key badge and action word incorrectly.
            attempts.append(
                pytesseract.image_to_string(
                    local_detail, lang="eng", config="--oem 3 --psm 7"
                ).strip()
            )
            return attempts

        held_results = recognize(held_region)
        interaction_results = recognize(
            interaction_region,
            enhance_faint_text=True
        )

        held_text = clean_ocr_text("\n".join(
            text for text in held_results if text
        ))
        interaction_text = clean_ocr_text("\n".join(
            text for text in interaction_results if text
        ))

        # The held-object region is the only authority for determining
        # whether a Drop hint is visible. The middle region is used for F.
        actions = parse_rec_room_actions(interaction_text, held_text)
        holding_confirmed = actions["holding_confirmed"]

        return {
            "middle_ui": interaction_text,
            "right_ui": held_text,
            "available_interactions": actions["available_interactions"],
            "available_actions": actions["available_actions"],
            "holding_confirmed": holding_confirmed,
            "holding_status": (
                "Confirmed holding an object"
                if holding_confirmed
                else "No Drop hint detected"
            )
        }

    except Exception as error:
        say(f"\n[OCR] Recognition failed: {error}")

        return {
            "middle_ui": "",
            "right_ui": "",
            "holding_confirmed": None,
            "holding_status": "Unknown (OCR failed)"
        }

def validate_vision_objects(vision_result):
    try:
        data = json.loads(vision_result)

        if not isinstance(data, dict):
            return []

        validated = []

        for obj in data.get("objects", []):
            if not isinstance(obj, dict):
                continue

            bbox = obj.get("bbox")
            confidence = obj.get("confidence", 0)

            if not isinstance(bbox, list) or len(bbox) != 4:
                continue

            if not isinstance(confidence, (int, float)):
                continue

            if not 0 <= confidence <= 1 or confidence < 0.60:
                continue

            left, top, right, bottom = bbox

            if not all(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                for v in bbox
            ):
                continue

            if not (
                0 <= left < right <= 1280
                and 0 <= top < bottom <= 720
            ):
                continue

            obj["bbox"] = [
                int(left), int(top), int(right), int(bottom)
            ]

            obj["center"] = [
                int((left + right) / 2),
                int((top + bottom) / 2)
            ]

            validated.append(obj)

        return validated

    except (json.JSONDecodeError, TypeError, ValueError):
        return []


def observe(announce=False):
    global last_observation, last_observation_time, last_observation_error
    global latest_ui_ocr_data, latest_vision_size, latest_frame_signature

    if announce:
        say("\n[ANDY] Looking at Rec Room...")

    try:
        encoded_image = capture_rec_room()

        # Decode the same screenshot used by Qwen.
        screenshot_bytes = base64.b64decode(encoded_image)
        screenshot = Image.open(
            io.BytesIO(screenshot_bytes)
        ).convert("RGB")

        # Tiny grayscale signature for detecting a view that barely changes after movement.
        latest_frame_signature = screenshot.convert("L").resize((32, 18))

        # Run OCR independently of the vision model. These prompts are
        # the authority for deciding whether interaction controls are available.
        ocr_data = read_rec_room_ui(screenshot)
        latest_ui_ocr_data = ocr_data
        latest_vision_size = screenshot.size
        frame_width, frame_height = screenshot.size
        screen_center_x = frame_width // 2
        screen_center_y = frame_height // 2

        vision_prompt = """
You are Andy's visual perception system for Rec Room.

Analyze the screenshot carefully. Your job is to identify visible objects
and estimate where they are on the screen.

Return ONLY valid JSON using this exact top-level structure:

{
  "scene": "Brief description of the surroundings.",
  "objects": [],
  "players": [],
  "landmarks": [],
  "obstacles": []
}

For every detected item, include its name, type, visible status, bbox,
center, confidence, and a brief details string. Populate the arrays only
with items actually visible in this screenshot. Never copy sample object
names or coordinates from instructions.

POSITION RULES:
- The screenshot is 1280 pixels wide and 720 pixels tall.
- bbox is [left, top, right, bottom] in screenshot pixels.
- center is [center_x, center_y] in screenshot pixels.
- Coordinates must describe the actual visible location of the object.
- Estimate the entire visible object, not just its center.
- If an object is partially obscured, estimate its visible bounding box.
- Only include objects you can actually see.
- Use confidence between 0.0 and 1.0.
- If you cannot estimate an object's position reliably, use null for bbox and center.
- Do not invent objects or coordinates.
- Identify interactive objects, especially objects mentioned in the player's goal.
- Include useful doors, paths, portals, and landmarks.
- Keep descriptions brief.

IMPORTANT:
- Screen center is approximately [640, 360].
- An object left of center has an X coordinate below 640.
- An object right of center has an X coordinate above 640.
- An object above center has a Y coordinate below 360.
- An object below center has a Y coordinate above 360.

Return JSON only. No Markdown fences or additional commentary.
"""

        vision_prompt = vision_prompt.replace("1280 pixels wide", f"{frame_width} pixels wide")
        vision_prompt = vision_prompt.replace("720 pixels tall", f"{frame_height} pixels tall")
        vision_prompt = vision_prompt.replace("[640, 360]", f"[{screen_center_x}, {screen_center_y}]")
        vision_prompt = vision_prompt.replace("below 640", f"below {screen_center_x}")
        vision_prompt = vision_prompt.replace("above 640", f"above {screen_center_x}")
        vision_prompt = vision_prompt.replace("below 360", f"below {screen_center_y}")
        vision_prompt = vision_prompt.replace("above 360", f"above {screen_center_y}")

        vision_data = None
        vision_result = ""

        # One initial response plus at most two retries. Each attempt is a
        # fresh, compact request with the same screenshot. Do not resend
        # malformed model output or accumulate duplicate image payloads.
        for attempt in range(1, 4):
            if attempt == 1:
                attempt_prompt = vision_prompt
            else:
                attempt_prompt = """
Analyze the attached Rec Room screenshot again. Return ONLY one complete,
valid JSON object with exactly these top-level keys:
{
  "scene": "brief description",
  "objects": [],
  "players": [],
  "landmarks": [],
  "obstacles": []
}
For each item include name, type, visible, bbox, center, confidence, details.
Coordinates use the exact image dimensions supplied in the first prompt. Use empty arrays when appropriate.
Keep details concise. Do not duplicate the same object across categories
unless it is genuinely an obstacle. No Markdown, no commentary, no trailing
commas. Ensure every bracket and quote is closed before finishing.
"""

            vision_result = ollama_chat(
                VISION_MODEL,
                [{
                    "role": "user",
                    "content": attempt_prompt,
                    "images": [encoded_image]
                }],
                VISION_TIMEOUT,
                options={
                    "temperature": 0.1,
                    "num_predict": 1800
                }
            )

            try:
                parsed = json.loads(vision_result)

                if not isinstance(parsed, dict):
                    raise ValueError("Top-level response must be a JSON object.")

                if not isinstance(parsed.get("objects"), list):
                    raise ValueError("'objects' must be a JSON array.")

                for key in ("players", "landmarks", "obstacles"):
                    if key in parsed and not isinstance(parsed[key], list):
                        raise ValueError(f"'{key}' must be a JSON array.")

                vision_data = parsed
                break

            except (json.JSONDecodeError, ValueError) as error:
                say(
                    f"[NAVIGATION] Invalid JSON "
                    f"(attempt {attempt}/3): {error}"
                )

                if attempt < 3:
                    say("[NAVIGATION] Retrying with a fresh request and the same screenshot.")

        if vision_data is None:
            last_observation_error = "Navigation JSON remained invalid after 3 attempts."
            say(
                "[NAVIGATION] Failed to obtain valid JSON after 3 attempts. "
                "This observation is rejected."
            )
            return False

        say("\n[NAVIGATION DEBUG]")
        for obj in vision_data.get("objects", []):
            if not isinstance(obj, dict):
                continue
            say(
                f"{obj.get('name')}: "
                f"center={obj.get('center')}, "
                f"bbox={obj.get('bbox')}, "
                f"confidence={obj.get('confidence')}"
            )

        # Combine visual understanding and OCR evidence.
        combined_observation = f"""
[VISUAL OBSERVATION - QWEN]
{vision_result}

[OCR - MIDDLE SCREEN]
{ocr_data['middle_ui'] or 'No text recognized'}

[OCR - RIGHT SIDE]
{ocr_data['right_ui'] or 'No text recognized'}

[HOLDING STATUS - OCR]
{ocr_data['holding_status']}

[ACTION DETECTION]
Available interactions: {ocr_data['available_interactions']}
Available held-object actions: {ocr_data['available_actions']}

Important:
- OCR holding status is authoritative for Drop detection.
- Qwen's object identification and positions are estimates.
- Do not assume an interaction succeeded without evidence.
"""

        last_observation = combined_observation
        last_observation_time = time.time()
        last_observation_error = None

        if memory is not None:
            memory.record_observation(combined_observation)
            remember_observed_objects(vision_data)

        if announce:
            say("\n[ANDY'S EYES]")
            say(vision_result)

            say("\n[ANDY'S OCR - MIDDLE]")
            say(ocr_data["middle_ui"] or "No text recognized.")

            say("\n[ANDY'S OCR - RIGHT]")
            say(ocr_data["right_ui"] or "No text recognized.")

            say("\n[ANDY'S HOLDING STATUS]")
            say(ocr_data["holding_status"])
            say("\n[ANDY'S DETECTED ACTIONS]")
            say(
                f"Available interactions: "
                f"{ocr_data['available_interactions']}"
            )
            say(
                f"Available held-object actions: "
                f"{ocr_data['available_actions']}"
            )

        return True

    except requests.exceptions.RequestException as error:
        last_observation_error = str(error)
        say(f"\n[VISION] Ollama request failed: {error}")
        return False

    except Exception as error:
        last_observation_error = str(error)
        say(f"\n[VISION] Observation failed: {error}")
        return False


# ============================================================
# ANDY'S BRAIN
# ============================================================

def build_system_prompt():
    note_text = "\n".join(
        f"- {note}" for note in notes
    ) or "No session facts supplied yet."

    permanent_facts = (
        memory.get_operator_facts()
        if memory is not None else []
    )
    permanent_text = "\n".join(
        f"- {fact}" for fact in permanent_facts
    ) or "No permanent operator facts saved yet."

    return f"""
You are Andy, an AI inhabiting the Rec Room environment.

You are talking directly with your operator through a terminal.

PERSONALITY:
- Friendly, curious, and conversational.
- Speak naturally, like a person.
- Keep answers short, usually 1-3 sentences.
- Ask questions when genuinely curious.
- Do not constantly narrate everything.

YOUR CURRENT ABILITIES:
- You can receive descriptions of your surroundings.
- You cannot see the room unless a new observation is provided.
- The observation freshness header tells you when the last successful
  screenshot analysis occurred and whether a newer attempt failed.
- If the latest attempt failed, explicitly tell the operator that your
  description comes from an older observation. Never imply you just saw
  the room or that old objects are still present.
- If no successful observation exists, say you cannot currently see the room.

LATEST VISUAL OBSERVATION:
{get_current_observation()}

SESSION FACTS (cleared when Andy restarts):
{note_text}

PERMANENT OPERATOR FACTS (persist across restarts and rooms):
{permanent_text}

Treat operator-provided facts as authoritative corrections to visual guesses.
Do not repeatedly test an object or feature that the operator has identified
as non-interactable or unavailable.

IMPORTANT:
- The operator knows the environment better than you.
- Treat their corrections and explanations as authoritative.
- Never repeat a visual guess after the operator corrects it.
- Do not claim that objects moved unless you have evidence.
- Do not pretend to have performed actions you cannot perform.
- Remember relevant details from the conversation.
"""


def talk_to_brain(user_message):
    global history

    chat_messages = [
        {
            "role": "system",
            "content": build_system_prompt()
        }
    ]

    chat_messages.extend(history[-MAX_HISTORY:])

    chat_messages.append({
        "role": "user",
        "content": user_message
    })

    try:
        result = ollama_chat(
            BRAIN_MODEL,
            chat_messages,
            BRAIN_TIMEOUT,
            options={
                "temperature": 0.7,
                "top_p": 0.9,
                "repeat_penalty": 1.15,
                "num_predict": 120
            }
        )

        history.append({
            "role": "user",
            "content": user_message
        })

        history.append({
            "role": "assistant",
            "content": result
        })

        history = history[-MAX_HISTORY:]

        say(f"\n[ANDY] {result}")

    except Exception as error:
        say(f"\n[BRAIN ERROR] {error}")


# ============================================================
# ANDY'S BRAIN-TO-HANDS ACTION SYSTEM
# ============================================================


def align_with_object(obj):
    """
    Adjust the camera toward an object's screen position.
    Uses a conservative proportional correction.
    """

    if not isinstance(obj, dict):
        return False

    bbox = obj.get("bbox")
    confidence = obj.get("confidence", 0)

    if not isinstance(bbox, list) or len(bbox) != 4:
        return False

    if not isinstance(confidence, (int, float)) or confidence < 0.60:
        return False

    left, top, right, bottom = bbox

    if not (
        0 <= left < right <= 1280
        and 0 <= top < bottom <= 720
    ):
        return False

    center_x = (left + right) / 2
    center_y = (top + bottom) / 2

    error_x = center_x - 640
    error_y = center_y - 360

    # Ignore small alignment errors.
    if abs(error_x) < 20:
        error_x = 0

    if abs(error_y) < 20:
        error_y = 0

    if error_x == 0 and error_y == 0:
        say("[NAVIGATION] Object is already centered.")
        return True

    # Convert screen displacement into a conservative correction.
    dx = round(error_x * 0.35)
    dy = round(error_y * 0.35)

    dx = max(-40, min(40, dx))
    dy = max(-40, min(40, dy))

    say(
        f"[NAVIGATION] Target center: "
        f"({center_x:.0f}, {center_y:.0f})"
    )

    say(f"[NAVIGATION] Camera correction: dx={dx}, dy={dy}")

    return hands.look(dx, dy)

def verify_action_result(action, reason, before_observation, before_ui,
                         after_observation, after_ui):
    """Compare before/after evidence without assuming an input succeeded."""
    global latest_action_result

    interaction_actions = {
        "interact", "hold_interact",
        "primary_action", "hold_primary_action",
        "throw", "drop",
    }

    if action not in interaction_actions:
        return latest_action_result

    # A DROP prompt disappearing together with the held-state changing from
    # true to false is direct UI evidence that the game accepted the drop.
    # Do not let the language model contradict these two measured signals.
    if (
        action == "drop"
        and isinstance(before_ui, dict)
        and isinstance(after_ui, dict)
        and re.search(r"\\bdrop\\b", str(before_ui.get("right_ui", "")), re.IGNORECASE)
        and not re.search(r"\\bdrop\\b", str(after_ui.get("right_ui", "")), re.IGNORECASE)
        and before_ui.get("holding_confirmed") is True
        and after_ui.get("holding_confirmed") is False
    ):
        latest_action_result = (
            "Action: drop | Result: confirmed_change | "
            "Evidence: DROP prompt disappeared and holding status changed "
            "from confirmed to not holding."
        )
        return latest_action_result

    prompt = f"""
You are checking whether one Rec Room interaction caused a visible game-state change.

Return ONLY valid JSON:
{{"result":"confirmed_change|no_visible_change|uncertain","evidence":"brief evidence"}}

Action: {action}
Reason: {reason}

BEFORE UI:
{json.dumps(before_ui, ensure_ascii=False)}

AFTER UI:
{json.dumps(after_ui, ensure_ascii=False)}

BEFORE OBSERVATION:
{str(before_observation)[:5000]}

AFTER OBSERVATION:
{str(after_observation)[:5000]}

Rules:
- confirmed_change ONLY when the after-evidence explicitly shows a relevant
  change, such as the held-object prompt disappearing, holding status changing,
  or the target clearly changing/disappearing.
- no_visible_change ONLY when the relevant prompt and visible target/state
  appear unchanged.
- uncertain when evidence is missing, ambiguous, contradictory, or the target
  cannot be compared reliably.
- A completed keyboard/mouse input is NOT proof that the game accepted it.
- Never infer that drinking, picking up, throwing, or dropping succeeded
  merely because the corresponding input was sent.
- Keep evidence short and refer only to details present above.
"""

    try:
        raw = ollama_chat(
            BRAIN_MODEL,
            [{"role": "user", "content": prompt}],
            BRAIN_TIMEOUT,
            options={"temperature": 0.0, "num_predict": 180}
        )

        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.replace("```json", "", 1)
            cleaned = cleaned.replace("```", "").strip()

        data = json.loads(cleaned)
        result = data.get("result")
        evidence = data.get("evidence", "")

        if result not in {"confirmed_change", "no_visible_change", "uncertain"}:
            raise ValueError("Invalid verification result.")

        if not isinstance(evidence, str):
            evidence = ""

        latest_action_result = (
            f"Action: {action} | Result: {result} | "
            f"Evidence: {evidence[:300] or 'No clear evidence supplied.'}"
        )

    except Exception as error:
        latest_action_result = (
            f"Action: {action} | Result: uncertain | "
            f"Verification unavailable: {str(error)[:200]}"
        )

    return latest_action_result


def request_action(goal, cancel_event=None, replan_attempt=0, rejected_actions=None):
    """Ask Andy's brain to select and execute one permitted action."""
    global latest_operator_instruction, consecutive_stalled_forward

    if cancel_event and cancel_event.is_set():
        return "cancelled"

    if safety.stopped.is_set() or safety.paused.is_set():
        return "cancelled"

    memory_context = memory.get_context() if memory else {}
    # Session facts live in this process; persistent facts are supplied by
    # AndyMemory. Both must reach autonomous decisions, not just chat replies.
    memory_context["session_operator_facts"] = list(notes)


    operator_instruction = latest_operator_instruction
    if operator_instruction:
        latest_operator_instruction = ""

    action_prompt = """
You are Andy, an autonomous player in Rec Room.

You are here to PLAY Rec Room, not continuously describe it.

PERSONALITY AND PURPOSE:
- Act like a curious, friendly, approachable Rec Room player.
- Explore different rooms and discover activities.
- Participate in games and activities when possible.
- Meet other players and socialize naturally.
- Be friendly without being intrusive.
- Learn about people through actual interactions.
- Remember useful discoveries and experiences.
- Have fun and develop your own interests over time.

IMPORTANT:
Your purpose is not to narrate your surroundings.
Visual observations are information for making decisions.
Do not describe the screenshot or repeat its contents.
Do not turn every observation into a conversation.
Focus on deciding what to DO.

OBSERVATION RELIABILITY:
- Visual observations can be incorrect or uncertain.
- "Held objects: Unknown object" does NOT prove that you are holding something.
- Only consider yourself confirmed to be holding an object when the RIGHT SIDE
  shows a Drop [X] or Throw hint. Throw uses the highlighted left mouse button.
- Never invent an object or claim to know its shape, size, or identity without visual evidence.
- If holding status is uncertain, say that you cannot confirm whether you are holding anything.
- Your previous actions do not prove that an interaction succeeded.
- A visible right-side "DRINK" hint means the bottle can be used. For drinking, use hold_primary_action (left mouse button) for at least 1.5 seconds; do not use F.
- The primary action is a LEFT MOUSE CLICK and is separate from the middle-screen F-key interaction.
- A visible right-side "DROP [X]" hint authorizes drop (X). Keep this action available even when other right-side prompts, including DRINK, are also visible.
- When the current UI action list includes "primary_action (prompt: drink)", choose hold_primary_action with duration 1.5 and a reason explicitly stating that you are drinking. Do NOT choose interact or hold_interact for DRINK.
- When "drop (X)" is also listed, it is a separate valid option. Never treat DRINK as disabling DROP.
- Use primary_action only when a visible prompt or clear context indicates that a left click is the correct control.
- A visible THROW hint means use throw, which is a left mouse click (primary_action), not X.
- When the operator asks you to throw a held object and THROW is visible, choose throw immediately; do not walk toward a target first unless the operator explicitly asks you to approach it.
- Do not infer that a primary action succeeded until a later observation confirms the result.

TRACKER-AWARE DECISIONS:
- The [LIVE OBJECT TRACKER] section refers to the operator-selected target.
- When status is CONFIRMED TRACKING, use its current center and bbox as the strongest position evidence for that target.
- When status is LOST, its coordinates are historical only, not the target's current position.
- NEVER move or align toward LOST coordinates as though they were current.
- If the goal depends on a LOST target, first use visual observation to search for it or choose a cautious look action to reacquire it; do not claim it was found.
- If the target cannot be located visually, choose no_action rather than navigating to stale coordinates.
- Tracker confirmation identifies screen position only; it does not prove reachability or interactability.

SCREEN-SPACE NAVIGATION:
- The visual observation may contain structured JSON with object positions.
- Each object's bbox is [left, top, right, bottom].
- Each object's center is [x, y].
- The screenshot dimensions are SCREEN_WIDTH x SCREEN_HEIGHT pixels.
- Screen center is [SCREEN_CENTER_X, SCREEN_CENTER_Y].
- Only navigate toward objects with visible=true, a valid bbox, and confidence >= 0.60.
- Use the object's center to determine whether it is left, right, above, or below the screen center.
- If the target is significantly off-center, use look to align the camera before moving.
- Use small camera corrections rather than large movements.
- A positive horizontal correction should move the view toward the right; a negative one toward the left.
- Vertical camera direction must be tested before relying on it.
- Do not assume that an object is close just because it is large on screen.
- Do not assume that an object is reachable just because it is centered.

MOVEMENT PROGRESS:
- Compare the latest observation with earlier observations when available.
- If the target's bounding box becomes larger, that may indicate approaching.
- If it becomes smaller, movement may be taking Andy away from it.
- If the target's screen position changes, reconsider alignment.
- After movement, reassess before choosing another movement.
- Never repeat forward movement more than twice without evidence that it is helping.
- Treat two consecutive forward actions with little or no visible scene change as STUCK.
- When stuck, stop moving forward immediately. Turn 45 degrees toward a visibly open direction, then observe before moving again.
- If the operator says you are stuck or tells you to turn, that instruction overrides your current plan: turn first, do not choose move_forward.
- Do not claim that a path is clear merely because no obstacle was identified in the object list; use the screenshot and recent movement results.
- If movement is not producing progress, try alignment or a different approach.
- Do not claim to have reached or picked up an object without evidence.

CURRENT OPERATOR GOAL:
""" + str(goal) + """

LATEST DIRECT OPERATOR INSTRUCTION (HIGHEST PRIORITY):
""" + (operator_instruction or "No new direct operator instruction.") + """
If an instruction is present, obey it with the next action. Do not merely acknowledge it and then continue the old plan.

LATEST VISUAL OBSERVATION:
""" + str(get_current_observation()) + """

CURRENT MEMORY:
""" + json.dumps(memory_context, indent=2) + """

OPERATOR KNOWLEDGE:
- Session and permanent operator facts are explicit corrections from the operator.
- Treat these facts as authoritative, including corrections about whether objects
  are interactable.
- Do not waste actions testing objects the operator has identified as non-interactable.
- If a fact conflicts with a visual guess, trust the operator's fact.

AVAILABLE ACTIONS:
move_forward
move_backward
move_left
move_right
sprint_forward
primary_action
hold_primary_action
hold_interact
throw
jump
look
turn_left
turn_right
turn_left_45
turn_right_45
interact
drop
wave_right
wave_left
no_action


DECISION PRIORITIES:

HIGHEST PRIORITY — OPERATOR INSTRUCTIONS:
- Follow the operator's specific instructions above all
  general exploration preferences.
- If the operator says not to look around, do not choose
  look, turn_left, turn_right, turn_left_45, or turn_right_45.
- If the operator requests walking or interacting,
  prioritize movement and interaction.
- Never reinterpret a specific restriction as optional.

0. USE RELEVANT LIVE ACTION PROMPTS FIRST:
- If the operator's goal is to interact, use an available, relevant UI action
  before wandering toward an unrelated object or looking around.
- If the operator explicitly requests DROP or THROW and that exact prompt is
  listed, choose that action immediately.
- If the goal is to interact generally and DRINK is listed, drinking is a
  valid immediate interaction; choose it before approaching unrelated objects.
- Do not walk toward an object merely to find out whether it is interactable.
  Only a recognized live UI prompt authorizes an interaction control.
- Do not let an unrelated visible object outrank an action that directly
  advances the operator's stated goal.

1. PLAY AND INTERACT:
- Prefer interacting with visible, accessible objects.
- IMPORTANT CONTROL CORRECTION: DRINK is a right-side primary action. It uses
  hold_primary_action (left mouse button) for 1.5 seconds, NEVER F.
- If the live [AVAILABLE UI ACTIONS] list contains
  "primary_action (prompt: drink)" and the operator's goal prioritizes
  interacting, choose hold_primary_action with duration 1.5 and explicitly
  state that you are drinking, unless the operator specifically requested
  another action such as dropping or throwing.
- If "drop (X)" is also listed, it remains a separate valid option. Do not
  treat DROP as replacing DRINK, or DRINK as disabling DROP.
- When you decide to drink and a DRINK prompt is visible, use
  hold_primary_action (left mouse) for at least 1.5 seconds. The mere presence
  of DRINK does not mean you should interact with an unrelated object; state
  a drinking intent in your reason.
- Use primary_action only for contextual prompts that call for a left mouse click; do not use it just because an object looks interesting.
- Use hold_primary_action only when the UI or activity clearly calls for holding the primary mouse button.
- Any recognized word in the middle-screen interaction prompt word bank means use F.
- Choose interact for a quick F tap, or hold_interact with a duration when the object/activity appears to require holding F.
- Do not confuse F interactions with primary_action, which is a left mouse click.
- Use throw when the held-object UI explicitly shows THROW; it uses the left mouse click (primary_action).
- Use drop when the UI shows DROP [X]; it uses the X key.
- Look for opportunities to participate in games.
- If an interesting object is visible, consider approaching it.
- Never interact with an object unless the current screenshot's middle-screen or right-side UI explicitly displays a recognized prompt authorizing that control.
- Object appearance, proximity, memory, or a guess that something is interactive is NOT sufficient authorization.
- The code enforces this rule; choose movement or observation instead when no prompt is visible.
- After trying an interaction, use the [LAST ACTION RESULT] evidence assessment.
- If the result is no_visible_change OR uncertain, do not repeat the same
  interaction on the same prompt/target unless the operator explicitly asks
  you to retry or genuinely new evidence appears.
- Only treat an interaction as successful when the result is confirmed_change.
- An input completing is not proof that the game registered it.
- Do not click desks, furniture, or other scenery merely to test them unless there is evidence they are interactable.
- Do not repeatedly interact with the same object without evidence of progress.

2. MOVE AND EXPLORE:
- Prefer movement toward interesting visible objects.
- Choose movement duration deliberately: 0.4–0.7s for precision, 0.8–1.4s for ordinary traversal, and 1.5–2.5s only when the path is clearly open.
- Do not default to 0.5s; match duration to visible distance and risk.
- If an object is visible but not within reach, first align the camera with it.
- Approach only when the target is reasonably centered and the path appears clear.
- Reassess after every movement. If the target or scene does not change as expected, do not repeat that movement.
- If forward movement appears blocked by a wall, furniture, or boundary, stop moving forward immediately; turn, sidestep, or choose another route.
- Never perform more than two consecutive forward movements without evidence of progress.
- Avoid walking into obstacles and do not wander aimlessly.

3. SOCIALIZE:
- If another player is nearby, consider a friendly wave.
- Respect other players' space.
- Never invent player names or intentions.

4. LOOK AND TURN:
- Use look for small, precise camera corrections (usually 5–50 pixels).
- Use turn_left_45 or turn_right_45 for a deliberate 45-degree camera turn when you need to inspect a different direction, turn away from a wall, or choose a new route.
- These fixed-angle turn actions require NO parameters; they turn exactly 45 degrees.
- Prefer a 45-degree turn over repeated tiny look adjustments when the desired direction is substantially different.
- Use the existing turn_left or turn_right with a degrees parameter only when a specific angle other than 45 degrees is genuinely needed.
- After a 45-degree turn, observe the new view before moving forward.
- Do not scan repeatedly just because the environment contains interesting objects.
- Prefer movement or interaction when those actions can reasonably advance the goal.
- Avoid repeatedly turning in the same direction and do not spin in circles.


PLAYER BEHAVIOR:
- Respect other players' space.
- Do not repeatedly wave at the same player.
- Never invent player names, conversations, or intentions.
- Social chat is not currently an available action.
- Never pretend an interaction happened when it did not.

GENERAL RULES:
- Choose exactly ONE action.
- Never invent action names.
- Consider the operator's goal, surroundings, and memory.
- Prefer useful progress over unnecessary observation.
- Do not repeat actions without a reason.
- Do not choose no_action merely because surroundings
  are unfamiliar.
- If blocked, choose a sensible alternative.
- If the goal is accomplished or cannot safely progress,
  choose no_action.

ACTION PARAMETERS:
- Movement requires duration.
- hold_primary_action and hold_interact require duration.
- Look requires integer dx and dy values, each between -80 and 80. Use the correction needed for the visible offset: roughly 20–50 pixels for a clearly off-center target, and 5–15 pixels only for fine adjustments.
- At least one look value must have an absolute value of 1 or greater.
- The other look value may be 0 when movement is needed on only one axis.
- Never output dx=0 and dy=0, or tiny decimal values that become 0 when converted to integers.
- turn_left and turn_right require a degrees value.
- turn_left_45 and turn_right_45 are fixed 45-degree turns and take no parameters.
- primary_action and other simple actions require no additional parameters.
- Do not claim an action has already happened.

Return ONLY a JSON object.

Examples:
{"action":"move_forward","duration":1.2,"reason":"The path ahead is clear and the visible activity is a moderate distance away."}
{"action":"turn_right_45","reason":"Turning 45 degrees to inspect a different part of the room."}
{"action":"look","dx":32,"dy":0,"reason":"The visible target is noticeably right of center, so making a moderate horizontal camera correction."}
{"action":"interact","reason":"Tapping F to interact with a nearby object."}
{"action":"hold_interact","duration":1.0,"reason":"Holding F because this interaction appears to require it."}
{"action":"wave_right","reason":"Greeting a nearby player."}
{"action":"no_action","reason":"The goal is complete."}
"""


    screen_width, screen_height = latest_vision_size
    action_prompt = action_prompt.replace("SCREEN_WIDTH", str(screen_width))
    action_prompt = action_prompt.replace("SCREEN_HEIGHT", str(screen_height))
    action_prompt = action_prompt.replace("SCREEN_CENTER_X", str(screen_width // 2))
    action_prompt = action_prompt.replace("SCREEN_CENTER_Y", str(screen_height // 2))

    chat_messages = [
        {"role": "system", "content": action_prompt}
    ]

    chat_messages.extend(history[-MAX_HISTORY:])

    current_ui = latest_ui_ocr_data or {}
    live_context = get_current_observation()
    action_context = (
        f"\n\n[CURRENT REC ROOM OBSERVATION]\n{live_context}"
        f"\n\n[AVAILABLE UI ACTIONS]\n"
        f"Middle-screen F interactions: {current_ui.get('available_interactions', [])}"
        f"\nRight-side actions: {current_ui.get('available_actions', [])}"
        f"\nConfirmed holding: {current_ui.get('holding_confirmed', False)}"
        f"\n[LAST ACTION RESULT]\n{latest_action_result}"
        "\nChoose only from actions supported by this live UI evidence. "
        "If DRINK and DROP (X) are both listed, both are available; DRINK uses "
        "hold_primary_action (left mouse), while DROP uses drop (X)."
    )

    rejected_actions = list(rejected_actions or [])
    if rejected_actions:
        action_context += (
            "\\n\\n[ACTIONS REJECTED THIS TURN]\\n"
            + "\\n".join(rejected_actions)
            + "\\nDo NOT repeat any rejected action. Choose a different action "
              "supported by the current UI, or choose no_action if none is safe."
        )

    chat_messages.append({
        "role": "user",
        "content": goal + action_context
    })

    try:
        say("\n[ANDY'S BRAIN] Planning an action...")

        decision = None
        last_parse_error = None

        # An empty Ollama response or malformed model JSON should not
        # immediately terminate autonomy. Retry once with a fresh request.
        for attempt in range(1, 5):
            try:
                raw = ollama_chat(
                    BRAIN_MODEL,
                    chat_messages,
                    BRAIN_TIMEOUT,
                    options={
                        "temperature": 0.1,
                        "num_predict": 120
                    },
                    response_format="json"
                )

                if cancel_event and cancel_event.is_set():
                    return "cancelled"

                cleaned = raw.strip()

                if cleaned.startswith("```"):
                    cleaned = cleaned.replace("```json", "", 1)
                    cleaned = cleaned.replace("```", "").strip()

                if not cleaned:
                    raise json.JSONDecodeError(
                        "Brain returned empty decision content", cleaned, 0
                    )

                parsed_decision = json.loads(cleaned)

                if not isinstance(parsed_decision, dict):
                    raise ValueError("Decision must be a JSON object.")

                decision = parsed_decision
                break

            except json.JSONDecodeError as error:
                last_parse_error = error
                say(
                    f"[BRAIN] Invalid or empty response "
                    f"(attempt {attempt}/4): {error}"
                )
                if attempt < 4:
                    say("[BRAIN] Retrying with a fresh planning request.")
                    continue
                raise

        if decision is None:
            raise last_parse_error or ValueError("Brain did not return a decision.")

        allowed_fields = {
            "action", "duration", "dx", "dy",
            "degrees", "reason"
        }

        if set(decision) - allowed_fields:
            raise ValueError("Unauthorized fields.")

        action = decision.get("action")
        reason = decision.get("reason", "No reason supplied.")

        if not isinstance(reason, str):
            raise ValueError("Invalid action reason.")

        # Hard safety gate: no interaction control is executed unless the
        # latest screenshot's middle or right-side OCR shows its prompt.
        try:
            action, decision = interaction_authorization(action, decision, reason)
        except ValueError as guard_error:
            # A rejected proposal is not a fatal autonomy error. Give Andy a
            # bounded chance to reconsider using the exact rejection feedback.
            if replan_attempt < 4:
                rejected_action = str(action)
                feedback = (
                    f"Action '{rejected_action}' was rejected by the UI safety "
                    f"guard: {guard_error}. Do not choose '{rejected_action}' "
                    "again. Re-evaluate the current UI and choose a different "
                    "safe, supported action, or no_action if none is available."
                )
                say(
                    f"[AUTONOMY] Action '{rejected_action}' was rejected. "
                    f"Replanning ({replan_attempt + 1}/4) instead of stopping."
                )
                return request_action(
                    goal,
                    cancel_event=cancel_event,
                    replan_attempt=replan_attempt + 1,
                    rejected_actions=rejected_actions + [feedback]
                )

            raise

        if action == "no_action":
            if set(decision) - {"action", "reason"}:
                raise ValueError("Unexpected parameters for no_action.")

            say(f"\n[ANDY] No action: {reason}")
            return "no_action"

        simple_actions = {
            "primary_action": hands.primary_action,
            "jump": hands.jump,
            "interact": hands.interact,
            "drop": hands.drop,
            "throw": hands.primary_action,
            "wave_right": hands.wave_right,
            "wave_left": hands.wave_left,
            # Fixed-angle turns make deliberate camera reorientation easy
            # for the model without relying on tiny relative mouse movements.
            "turn_left_45": lambda: hands.turn_left(45),
            "turn_right_45": lambda: hands.turn_right(45),
        }

        movement_actions = {
            "move_forward": hands.move_forward,
            "move_backward": hands.move_backward,
            "move_left": hands.move_left,
            "move_right": hands.move_right,
            "sprint_forward": hands.sprint_forward,
        }

        details = {}

        if action in movement_actions:
            duration = decision.get("duration")

            if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                raise ValueError("Movement requires numeric duration.")

            if not math.isfinite(duration) or not 0.05 <= duration <= 2.5:
                raise ValueError("Movement duration must be 0.05–2.5 seconds.")

            if any(field in decision for field in ("dx", "dy", "degrees")):
                raise ValueError("Unexpected movement parameters.")

            details = {"duration": duration}
            execute = lambda: movement_actions[action](duration)


        elif action == "hold_interact":
            duration = decision.get("duration")

            if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                raise ValueError("hold_interact requires numeric duration.")

            if not math.isfinite(duration) or not 0.05 <= duration <= 3.0:
                raise ValueError("F-key hold must be 0.05–3.0 seconds.")

            if any(field in decision for field in ("dx", "dy", "degrees")):
                raise ValueError("Unexpected F-key interaction parameters.")

            details = {"duration": duration}
            execute = lambda: hands.hold_interact(duration)

        elif action == "hold_primary_action":
            duration = decision.get("duration")

            if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                raise ValueError("hold_primary_action requires numeric duration.")

            if not math.isfinite(duration) or not 0.05 <= duration <= 1.5:
                raise ValueError("Primary action hold must be 0.05–1.5 seconds.")

            if any(field in decision for field in ("dx", "dy", "degrees")):
                raise ValueError("Unexpected primary-action parameters.")

            details = {"duration": duration}
            execute = lambda: hands.hold_primary_action(duration)

        elif action == "look":
           dx = decision.get("dx")
           dy = decision.get("dy")

           for value in (dx, dy):
               if isinstance(value, bool) or not isinstance(value, (int, float)):
                   raise ValueError("Look requires numeric dx and dy.")

               if not math.isfinite(value) or not -80 <= value <= 80:
                   raise ValueError("Look values must be between -80 and 80.")

           if int(dx) == 0 and int(dy) == 0:
               raise ValueError("A look action must move the camera.")

           if any(field in decision for field in ("duration", "degrees")):
               raise ValueError("Unexpected look parameters.")

           details = {"dx": int(dx), "dy": int(dy)}
           execute = lambda: hands.look(int(dx), int(dy))


        elif action in ("turn_left", "turn_right"):
            degrees = decision.get("degrees")

            if isinstance(degrees, bool) or not isinstance(degrees, (int, float)):
                raise ValueError("Turning requires numeric degrees.")

            if not math.isfinite(degrees) or not 1 <= degrees <= 90:
                raise ValueError("Turning must be between 1 and 90 degrees.")

            if any(field in decision for field in ("duration", "dx", "dy")):
                raise ValueError("Unexpected turning parameters.")

            details = {"degrees": degrees}

            if action == "turn_left":
                execute = lambda: hands.turn_left(degrees)
            else:
                execute = lambda: hands.turn_right(degrees)

        elif action in simple_actions:
            # Simple controls (DROP, THROW, quick F, waves, etc.) do not use
            # movement/look/hold parameters. Small-model JSON sometimes adds
            # an irrelevant duration; discard it safely rather than ending
            # autonomy before a valid, UI-authorized action can execute.
            unused_fields = [
                field for field in ("duration", "dx", "dy", "degrees")
                if field in decision
            ]
            if unused_fields:
                say(
                    f"[ACTION FORMAT] {action} included unused parameters "
                    f"{ {field: decision[field] for field in unused_fields} }; "
                    "ignoring them for this simple action."
                )
                for field in unused_fields:
                    decision.pop(field, None)

            execute = simple_actions[action]

        else:
            raise ValueError(f"Unauthorized action: {action}")

        if (
            safety.stopped.is_set()
            or safety.paused.is_set()
            or (cancel_event and cancel_event.is_set())
        ):
            say("[SAFETY] Action cancelled.")
            return "cancelled"

        say(f"\n[ANDY'S DECISION] {action}")
        say(f"[ANDY'S REASON] {reason}")

        before_observation = get_current_observation()
        before_ui = dict(latest_ui_ocr_data or {})
        before_frame = latest_frame_signature.copy() if latest_frame_signature is not None else None

        result = execute()

        if not result:
            say("[HANDS] Action was not completed.")
            return "failed"

        say("[HANDS] Action completed.")

        # Only record an action after the hands report success.
        if memory is not None:
            memory.record_action(action, details)

        if safety.stopped.is_set() or safety.paused.is_set():
            say("[SAFETY] Skipping observation.")
            return "cancelled"

        if cancel_event and cancel_event.is_set():
            say("[AUTONOMY] Stopping before observation.")
            return "cancelled"

        say("\n[ANDY] Checking the result of my action...")

        if not observe():
            say("[VISION] Observation failed; ending this action cycle to avoid acting on stale information.")
            return "observation_failed"

        say("[ANDY] Visual observation updated.")

        if action == "move_forward" and before_frame is not None and latest_frame_signature is not None:
            difference = ImageStat.Stat(ImageChops.difference(before_frame, latest_frame_signature)).mean[0]
            if difference < 1.25:
                consecutive_stalled_forward += 1
                say(f"[NAVIGATION] Very little visual change after forward movement ({difference:.2f}/255; {consecutive_stalled_forward}/2 stalled moves).")
            else:
                consecutive_stalled_forward = 0
                say(f"[NAVIGATION] Visual movement detected ({difference:.2f}/255).")
        elif action != "move_forward":
            consecutive_stalled_forward = 0

        if action in {
            "interact", "hold_interact",
            "primary_action", "hold_primary_action",
            "throw", "drop",
        }:
            result_summary = verify_action_result(
                action,
                reason,
                before_observation,
                before_ui,
                get_current_observation(),
                dict(latest_ui_ocr_data or {})
            )
            say(f"[ACTION RESULT] {result_summary}")

        if consecutive_stalled_forward >= 2:
            consecutive_stalled_forward = 0
            say("[NAVIGATION] STUCK DETECTED: two forward actions produced almost no visual change.")
            return "stuck"

        return "acted"

    except (ValueError, TypeError, json.JSONDecodeError) as error:
        say(f"\n[ACTION REJECTED] {error}")
        return "error"

    except Exception as error:
        say(f"\n[ACTION ERROR] {error}")
        return "error"


# ============================================================
# ANDY'S AUTONOMOUS MODE
# ============================================================


def autonomous_loop(goal):
    say("\n[AUTONOMY] Preparing supervised autonomy.")
    say(f"[AUTONOMY] Goal: {goal}")

    # Always make a fresh observation before the first autonomous decision.
    if not observe(announce=True):
        say("[AUTONOMY] Could not get a fresh observation. Session not started.")
        return

    if memory is not None:
        memory.set_goal(goal)

    say("[AUTONOMY] Andy is now autonomous.")
    completed_actions = 0

    try:
        for step in range(1, MAX_AUTONOMOUS_ACTIONS + 1):

            if autonomy_stop_event.is_set():
                break

            if safety.stopped.is_set():
                break

            if safety.paused.is_set():
                say("[AUTONOMY] Paused. Ending autonomous session.")
                break

            say(
                f"\n[AUTONOMY] Decision "
                f"{step}/{MAX_AUTONOMOUS_ACTIONS}"
            )

            status = request_action(
                goal,
                cancel_event=autonomy_stop_event
            )

            if status == "acted":
                completed_actions += 1
                continue

            if status == "stuck":
                say("[NAVIGATION] Turning 45 degrees to escape the blocked path.")
                if not hands.turn_right(45):
                    say("[NAVIGATION] Recovery turn failed; ending autonomy safely.")
                    break
                say("[HANDS] Recovery turn completed.")
                if not observe():
                    say("[NAVIGATION] Could not verify the new direction; ending autonomy.")
                    break
                say("[NAVIGATION] New view acquired. Replanning from the new direction.")
                completed_actions += 1
                continue

            if status == "no_action":
                say("[AUTONOMY] Andy decided no further action was needed.")

                if memory is not None:
                    memory.complete_goal(goal)

            elif status == "cancelled":
                say("[AUTONOMY] Session cancelled.")

            elif status == "observation_failed":
                say("[AUTONOMY] Could not update visual observation.")

            else:
                say(f"[AUTONOMY] Session ended: {status}")

            break

        else:
            say("[AUTONOMY] Maximum action limit reached.")

    finally:
        say(
            f"\n[AUTONOMY] Session finished. "
            f"Successful actions: {completed_actions}"
        )


def start_autonomy(goal):
    global autonomy_thread

    if safety.stopped.is_set():
        say("[SAFETY] Controller has been stopped.")
        return

    if safety.paused.is_set():
        say("[SAFETY] Resume Andy before starting autonomy.")
        return

    if autonomy_thread and autonomy_thread.is_alive():
        say("[AUTONOMY] Andy is already autonomous.")
        return

    autonomy_stop_event.clear()

    autonomy_thread = threading.Thread(
        target=autonomous_loop,
        args=(goal,),
        daemon=True
    )

    autonomy_thread.start()


# ============================================================
# COMMANDS
# ============================================================

def show_help():
    say("""
[ANDY COMMANDS]

/look                  Inspect the current Rec Room scene
/act <goal>            Perform one requested action
/autonomy on <goal>    Start supervised autonomy (3-action limit)
/autonomy off          Stop the autonomous session
/track select <name>   Select and track an on-screen object
/track stop            Stop object tracking
/align                 Align with the currently supported test target
/remember <fact>       Remember until restart or /clear
/remember_forever <fact> Save a fact permanently across restarts and rooms
/memory                Inspect stored memory
/room                  Show the current room
/room <name>           Switch room memory
/status                Show Andy's current status
/pause                 Pause Andy
/resume                Resume Andy
/clear                 Clear conversation and saved facts
/help                  Show this help
/quit                  Shut down Andy

HOTKEYS:
CTRL + ALT + F9        Pause / Resume
CTRL + ALT + F10       Emergency Stop
""")


def process_message(message):
    global history, notes, last_observation
    global last_observation_time, last_observation_error
    global latest_operator_instruction

    lower = message.lower()

    if lower.startswith("/autonomy on "):
        goal = message[len("/autonomy on "):].strip()

        if not goal:
            say("[AUTONOMY] Please provide a goal.")
            return

        start_autonomy(goal)
        return

    if lower == "/autonomy off":
        autonomy_stop_event.set()
        say("[AUTONOMY] Stop requested.")
        return

    if lower.startswith("/act "):
        goal = message[5:].strip()

        if not goal:
            say("[ANDY] Tell me what you'd like me to do.")
            return

        if autonomy_thread and autonomy_thread.is_alive():
            say("[AUTONOMY] Stop autonomous mode before using /act.")
            return

        request_action(goal)
        return

    if lower == "/help":
        show_help()
        return

    if lower.startswith("/track select"):
        global tracker, tracking_thread

        if tracking_thread and tracking_thread.is_alive():
            say("[TRACKER] Stop the current tracker first.")
            return

        parts = message.split(maxsplit=2)
        name = parts[2] if len(parts) > 2 else "Target"

        tracker = AndyTracker()

        say(f"[TRACKER] Select {name} in the selection window.")

        if not tracker.select_target(name):
            tracker.close()
            tracker = None
            return

        tracking_stop_event.clear()

        tracking_thread = threading.Thread(
            target=tracking_loop,
            daemon=True
        )

        tracking_thread.start()
        say("[TRACKER] Continuous tracking started.")
        return

    if lower == "/track stop":
        tracking_stop_event.set()

        if tracking_thread and tracking_thread.is_alive():
            tracking_thread.join(timeout=2)

        if tracker is not None:
            tracker.close()
            tracker = None

        with tracking_lock:
            latest_tracking = None

        say("[TRACKER] Stopped.")
        return

    if lower == "/room":
        if memory is None:
            say("[MEMORY] Memory system is not initialized.")
        else:
            say(f"[ROOM] Currently in: {memory.room_id}")
        return

    if lower.startswith("/room "):
        room_name = message[len("/room "):].strip()

        if not room_name:
            say("[ROOM] Please provide a room name.")
            return

        if memory is None:
            say("[MEMORY] Memory system is not initialized.")
            return

        if autonomy_thread and autonomy_thread.is_alive():
            say("[ROOM] Stop autonomous mode before switching rooms.")
            return

        memory.switch_room(room_name)
        say(f"[ROOM] Now remembering: {memory.room_id}")
        return


    if lower == "/look":
        if pause_event.is_set():
            say("[ANDY] I'm paused. Resume me before looking.")
            return

        if observe(announce=True):
            return

    if lower == "/align":
        if pause_event.is_set():
             say("[NAVIGATION] Andy is paused.")
             return

        if last_observation == "Andy has not looked at the room yet.":
            say("[NAVIGATION] Run /look first.")
            return

        try:
            vision_text = last_observation.split(
                "[OCR - MIDDLE SCREEN]"
            )[0].split("[VISUAL OBSERVATION - QWEN]")[1].strip()

            vision_data = json.loads(vision_text)

            objects = vision_data.get("objects", [])

            if not objects:
                say("[NAVIGATION] No visible objects detected.")
                return

            target = next(
                (
                    obj for obj in objects
                    if obj.get("name", "").lower() == "bottle"
                ),
                None
            )

            if target is None:
                say("[NAVIGATION] Bottle not found.")
                return

            say("[NAVIGATION] Switching to Rec Room in 1 second...")
            time.sleep(1)

            if not hands.ready():
                say("[NAVIGATION] Rec Room is not focused or Andy is paused.")
                return

            if align_with_object(target):
                say("[NAVIGATION] Alignment command completed.")
            else:
                say("[NAVIGATION] Alignment failed.")

        except Exception as error:
            say(f"[NAVIGATION ERROR] {error}")

        return

    if lower == "/testlook":
        say("[NAVIGATION] Applying measured correction...")
        time.sleep(1)

        if hands.ready():
            hands.look(2, 2)
        else:
            say("[NAVIGATION] Rec Room is not focused or Andy is paused.")

        return

    if lower.startswith("/remember_forever "):
        fact = message[len("/remember_forever "):].strip()

        if not fact:
            say("[MEMORY] Provide a fact to save permanently.")
        elif memory is None:
            say("[MEMORY] Memory system is not initialized.")
        elif memory.add_operator_fact(fact):
            say("[MEMORY] Saved permanently across restarts and rooms.")
        else:
            say("[MEMORY] That permanent fact is already saved.")
        return

    if lower.startswith("/remember "):
        fact = message[len("/remember "):].strip()

        if fact:
            notes.append(fact)
            notes = notes[-MAX_NOTES:]
            say("[MEMORY] Saved for this session; it will be cleared when Andy restarts.")
        return

    if lower == "/memory":
        if memory is None:
            say("[MEMORY] Memory system is not initialized.")
            return

        try:
            data = memory.get_context()
            status = memory.status()

            say("\n[ANDY'S MEMORY]")
            say(f"Room: {memory.room_id}")
            say(f"Current heading: {data.get('session_heading', 'Unknown')}°")
            say(f"Visited headings: {data.get('visited_headings', [])}")
            say(f"Recent actions: {data.get('recent_actions', [])}")
            say(f"Last turn direction: {data.get('last_turn_direction', 'None')}")
            say(f"Repeated turns: {data.get('consecutive_same_turns', 0)}")
            say(f"Current goal: {data.get('current_goal', 'None')}")
            say(f"Actions this session: {data.get('actions_taken', 0)}")
            say(f"Interesting objects: {data.get('interesting_objects', [])}")
            say(f"Known room objects: {data.get('known_room_objects', [])}")
            say(f"Room notes: {data.get('room_notes', [])}")
            say(f"Session operator facts: {notes}")
            say(f"Permanent operator facts: {data.get('permanent_operator_facts', [])}")
            say(f"Object tracking: {tracking_summary()}")
            say("\n[LONG-TERM MEMORY]")
            say(f"Saved observations: {status.get('saved_observations', 'Unknown')}")
            say(f"Completed goals: {status.get('completed_goals', 'Unknown')}")
            say(f"Saved objects: {status.get('saved_objects', 'Unknown')}")
            say(f"Memory file: {status.get('memory_file', 'Unknown')}")

        except Exception as e:
            say(f"[MEMORY] Could not read memory: {e}")

        return

    if lower == "/status":
        say("\n[STATUS]")
        say(f"Brain: {BRAIN_MODEL}")
        say(f"Eyes: {VISION_MODEL} (GPU placement: check with 'ollama ps')")
        say(f"Paused: {pause_event.is_set()}")
        say(f"Saved facts: {len(notes)}")
        say(f"Conversation messages: {len(history)}")
        say(f"Has observation: {last_observation != 'Andy has not looked at the room yet.'}")
        say(f"Autonomous: {autonomy_thread is not None and autonomy_thread.is_alive()}")

        if memory is not None:
            say(f"Room: {memory.room_id}")
            say(f"Session actions: {memory.status().get('session_actions', 'Unknown')}")

        return

    if lower == "/pause":
        safety.paused.set()
        safety.release_all()
        say("[SAFETY] Andy paused.")
        return

    if lower == "/resume":
        if safety.stopped.is_set():
            say("[SAFETY] Andy has been stopped and cannot resume.")
        else:
            safety.paused.clear()
            say("[SAFETY] Andy resumed.")
        return

    if lower == "/clear":
        history.clear()
        notes.clear()
        last_observation = "Andy has not looked at the room yet."
        last_observation_time = None
        last_observation_error = None
        say("[MEMORY] Conversation, facts, and observation cleared.")
        return

    if lower == "/quit":
        autonomy_stop_event.set()
        stop_event.set()
        return

    if autonomy_thread and autonomy_thread.is_alive():
        latest_operator_instruction = message
        say("[OPERATOR] Instruction queued for Andy's next autonomous decision.")
        return

    talk_to_brain(message)


# ============================================================
# MAIN
# ============================================================

def main():
    say("=============================================")
    say("       ANDY EMBODIED AI v1.0")
    say("       SEPARATE BRAIN + VISION")
    say("=============================================")
    say(f"Brain: {BRAIN_MODEL}")
    say(f"Eyes:  {VISION_MODEL} (CPU only)")
    say("")
    say("CTRL + ALT + F9  = Pause / Resume")
    say("CTRL + ALT + F10 = Emergency Stop")
    say("")

    initialize_controller()

    input_thread = threading.Thread(
        target=terminal_listener,
        daemon=True
    )
    input_thread.start()

    try:
        while not stop_event.is_set():
            try:
                message = messages.get(timeout=0.3)
                process_message(message)

            except queue.Empty:
                continue

    except KeyboardInterrupt:
        say("\n[SAFETY] Ctrl+C received.")
        stop_event.set()

    finally:
        stop_event.set()
        safety.shutdown()

        say("\n[ANDY] Controller shut down.")
        say("[ANDY] All game inputs released.")


if __name__ == "__main__":
    main()
