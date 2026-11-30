import math
import json
import re
import threading
from pathlib import Path
from datetime import datetime, timezone


MEMORY_DIR = Path(__file__).parent / "memory"
ROOMS_DIR = MEMORY_DIR / "rooms"
PEOPLE_DIR = MEMORY_DIR / "people"

MAX_RECENT_ACTIONS = 12
MAX_OBSERVATIONS = 40
MAX_OBJECTS = 60


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_filename(value):
    value = str(value).lower().strip()
    value = re.sub(r"[^a-z0-9_-]+", "_", value)
    return value.strip("_") or "unknown"


class AndyMemory:
    def __init__(self, room_id="dorm_room"):
        self.lock = threading.RLock()

        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        ROOMS_DIR.mkdir(parents=True, exist_ok=True)
        PEOPLE_DIR.mkdir(parents=True, exist_ok=True)

        self.room_id = safe_filename(room_id)
        self.room_file = ROOMS_DIR / f"{self.room_id}.json"

        self.session = {
            "current_heading": 0,
            "visited_headings": [],
            "interesting_objects": [],
            "recent_actions": [],
            "last_turn_direction": None,
            "consecutive_same_turns": 0,
            "current_goal": None,
            "actions_taken": 0,
        }

        self.room = {
            "room_name": self.room_id,
            "interesting_objects": [],
            "observations": [],
            "notes": [],
            "completed_goals": [],
            "last_updated": None,
        }

        self.profile_file = MEMORY_DIR / "andy_profile.json"
        self.people_file = PEOPLE_DIR / "people.json"

        self.profile = {
            "name": "Andy",
            "interests": [],
            "personality": [],
            "conversation_preferences": [],
            "operator_facts": [],
        }

        self.people = {}

        self.load_room()
        self.load_global_memory()

        self.mark_heading_visited()

    def _load_json(self, path, default):
        try:
            if path.exists():
                with path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
                if isinstance(data, type(default)):
                    return data
        except (OSError, json.JSONDecodeError) as error:
            print(f"[MEMORY] Could not load {path.name}: {error}")

        return default

    def _write_json(self, path, data):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")

            with temporary.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=2, ensure_ascii=False)

            temporary.replace(path)

        except OSError as error:
            print(f"[MEMORY] Could not save {path.name}: {error}")

    def load_room(self):
        with self.lock:
            self.room = self._load_json(self.room_file, self.room)
            self.room["room_name"] = self.room_id
            print(f"[MEMORY] Room memory loaded: {self.room_id}")

    def load_global_memory(self):
        with self.lock:
            self.profile = self._load_json(
                self.profile_file, self.profile
            )
            self.people = self._load_json(
                self.people_file, self.people
            )
            # Older profile files predate operator_facts.
            self.profile.setdefault("operator_facts", [])

            # Migrate the old DRINK mapping to the operator's corrected control.
            # DRINK is a right-side primary action (left mouse), never F.
            legacy_drink_fact = (
                "When an action requires drinking, use hold_interact "
                "for at least 1.5 seconds."
            )
            corrected_drink_fact = (
                "When drinking, use hold_primary_action (left mouse button) "
                "for at least 1.5 seconds; do not use F."
            )
            migrated = False
            facts = self.profile.get("operator_facts", [])
            if isinstance(facts, list):
                for item in facts:
                    if (
                        isinstance(item, dict)
                        and isinstance(item.get("fact"), str)
                        and item["fact"].strip().casefold()
                        == legacy_drink_fact.casefold()
                    ):
                        item["fact"] = corrected_drink_fact
                        item["updated_at"] = timestamp()
                        migrated = True

            if migrated:
                self.save_global_memory()
                print("[MEMORY] Migrated outdated DRINK control fact to left mouse.")
            print("[MEMORY] Global memory loaded.")

    def save_room(self):
        with self.lock:
            self.room["last_updated"] = timestamp()
            self._write_json(self.room_file, self.room)

    def save_global_memory(self):
        with self.lock:
            self._write_json(self.profile_file, self.profile)
            self._write_json(self.people_file, self.people)

    def switch_room(self, room_id):
        with self.lock:
            self.save_room()

            self.room_id = safe_filename(room_id)
            self.room_file = ROOMS_DIR / f"{self.room_id}.json"

            self.room = {
                "room_name": self.room_id,
                "interesting_objects": [],
                "observations": [],
                "notes": [],
                "completed_goals": [],
                "last_updated": None,
            }

            self.session = {
                "current_heading": 0,
                "visited_headings": [],
                "interesting_objects": [],
                "recent_actions": [],
                "last_turn_direction": None,
                "consecutive_same_turns": 0,
                "current_goal": None,
                "actions_taken": 0,
            }

            self.load_room()
            self.mark_heading_visited()

            print(f"[MEMORY] Switched to room: {self.room_id}")

   
    def mark_heading_visited(self):
        heading = self.session["current_heading"] % 360
        sector = int(round(heading / 45) * 45) % 360

        if sector not in self.session["visited_headings"]:
            self.session["visited_headings"].append(sector)

    def record_action(self, action, details=None):
        with self.lock:
            self.session["recent_actions"].append({
                "action": action,
                "details": details,
                "time": timestamp(),
            })

            self.session["recent_actions"] = (
                self.session["recent_actions"][-MAX_RECENT_ACTIONS:]
            )

            self.session["actions_taken"] += 1

            if action in ("turn_left", "turn_right"):
                degrees = 45

                if isinstance(details, dict):
                    supplied_degrees = details.get("degrees", 45)

                    if (
                        isinstance(supplied_degrees, (int, float))
                        and not isinstance(supplied_degrees, bool)
                        and math.isfinite(supplied_degrees)
                    ):
                        degrees = max(0, min(90, supplied_degrees))

                if action == "turn_right":
                    self.session["current_heading"] += degrees
                else:
                    self.session["current_heading"] -= degrees

                self.session["current_heading"] %= 360

                if action == self.session["last_turn_direction"]:
                    self.session["consecutive_same_turns"] += 1
                else:
                    self.session["consecutive_same_turns"] = 1

                self.session["last_turn_direction"] = action
                self.mark_heading_visited()

            else:
                self.session["last_turn_direction"] = None
                self.session["consecutive_same_turns"] = 0

    def record_observation(self, observation):
        if not observation:
            return

        with self.lock:
            self.room["observations"].append({
                "description": str(observation)[:1000],
                "time": timestamp(),
            })

            self.room["observations"] = (
                self.room["observations"][-MAX_OBSERVATIONS:]
            )

            self.save_room()

    def add_interesting_object(self, name, description=""):
        name = str(name).strip()
        if not name:
            return

        with self.lock:
            item = {
                "name": name,
                "description": str(description)[:300],
                "last_seen": timestamp(),
            }

            self.session["interesting_objects"].append(item)
            self.session["interesting_objects"] = (
                self.session["interesting_objects"][-MAX_OBJECTS:]
            )

            existing = self.room["interesting_objects"]

            match = next(
                (
                    obj for obj in existing
                    if obj.get("name", "").lower() == name.lower()
                ),
                None
            )

            if match:
                match.update(item)
            else:
                existing.append(item)

            self.room["interesting_objects"] = existing[-MAX_OBJECTS:]
            self.save_room()

    def set_goal(self, goal):
        with self.lock:
            self.session["current_goal"] = str(goal)

    def complete_goal(self, goal):
        with self.lock:
            self.room["completed_goals"].append({
                "goal": str(goal),
                "completed_at": timestamp(),
            })

            self.room["completed_goals"] = (
                self.room["completed_goals"][-30:]
            )

            self.session["current_goal"] = None
            self.save_room()

    def add_note(self, note):
        note = str(note).strip()
        if not note:
            return

        with self.lock:
            self.room["notes"].append({
                "note": note[:500],
                "time": timestamp(),
            })

            self.room["notes"] = self.room["notes"][-30:]
            self.save_room()

    def add_operator_fact(self, fact):
        fact = str(fact).strip()
        if not fact:
            return False

        with self.lock:
            facts = self.profile.setdefault("operator_facts", [])
            if any(
                isinstance(item, dict)
                and item.get("fact", "").casefold() == fact.casefold()
                for item in facts
            ):
                return False

            facts.append({
                "fact": fact[:500],
                "saved_at": timestamp(),
            })
            self.profile["operator_facts"] = facts[-100:]
            self.save_global_memory()
            return True

    def get_operator_facts(self):
        with self.lock:
            return [
                item.get("fact", "")
                for item in self.profile.get("operator_facts", [])
                if isinstance(item, dict) and item.get("fact")
            ]

    def remember_person(self, name, details=""):
        name = str(name).strip()
        if not name:
            return

        with self.lock:
            key = safe_filename(name)

            person = self.people.get(key, {
                "name": name,
                "shared_details": [],
                "interactions": [],
            })

            if details:
                person["shared_details"].append({
                    "detail": str(details)[:500],
                    "time": timestamp(),
                })
                person["shared_details"] = (
                    person["shared_details"][-20:]
                )

            person["last_interaction"] = timestamp()
            self.people[key] = person

            self.save_global_memory()

    def get_context(self):
        with self.lock:
            return {
                "room": self.room_id,
                "session_heading": round(
                    self.session["current_heading"]
                ),
                "visited_headings": list(
                    self.session["visited_headings"]
                ),
                "recent_actions": [
                    item["action"]
                    for item in self.session["recent_actions"][-6:]
                ],
                "consecutive_same_turns": (
                    self.session["consecutive_same_turns"]
                ),
                "last_turn_direction": (
                    self.session["last_turn_direction"]
                ),
                "session_objects": [
                    item["name"]
                    for item in self.session["interesting_objects"][-10:]
                ],
                "known_room_objects": [
                    item["name"]
                    for item in self.room["interesting_objects"][-15:]
                ],
                "room_notes": [
                    item["note"]
                    for item in self.room["notes"][-8:]
                ],
                "permanent_operator_facts": self.get_operator_facts(),
                "current_goal": self.session["current_goal"],
                "actions_taken": self.session["actions_taken"],
            }

    def status(self):
        with self.lock:
            return {
                "room": self.room_id,
                "session_actions": self.session["actions_taken"],
                "visited_directions": len(
                    self.session["visited_headings"]
                ),
                "session_objects": len(
                    self.session["interesting_objects"]
                ),
                "saved_room_objects": len(
                    self.room["interesting_objects"]
                ),
                "saved_observations": len(
                    self.room["observations"]
                ),
                "known_people": len(self.people),
                "room_file": str(self.room_file),
                "people_file": str(self.people_file),
            }
