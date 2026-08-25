"""
Mutant Filters — MediaPipe → OSC bridge
----------------------------------------
Runs MediaPipe Hands + Face Mesh on webcam input, does lightweight gesture
classification in Python, and streams landmark + gesture data to
TouchDesigner over OSC.

Install:
    pip install mediapipe opencv-python python-osc

TouchDesigner side:
    Add an OSC In CHOP, set "Network Port" to OSC_PORT below (default 7000).
    Each address below becomes a channel group you can reference in your
    filter networks (Human Torch / Wolverine / Cyclops).

OSC address schema
-------------------
/hand/{i}/present            1 float   (1.0 = hand detected this frame, 0.0 = not)
/hand/{i}/handedness         1 string  ("Left" / "Right")
/hand/{i}/landmarks          63 floats (21 landmarks * x,y,z, normalized 0-1, z relative depth)
/hand/{i}/fingertip_velocity 4 floats  (index, middle, ring, pinky — normalized units/sec)
/hand/{i}/fist               1 float   (1.0 = fist closed, else 0.0) -> Wolverine trigger
/hand/{i}/palm_center        3 floats  (x, y, z) -> useful for claw/flame origin

/face/present                 1 float
/face/visor_landmarks         15 floats (5 points * x,y,z around the eye/brow region,
                                          enough to place + scale a visor overlay)
/face/temple_touch            1 float   (1.0 = a fingertip is near a temple) -> Cyclops laser trigger

i = 0 for the first detected hand, 1 for the second (if present).
"""

import time
import math
import cv2
import mediapipe as mp
from pythonosc.udp_client import SimpleUDPClient

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OSC_IP = "127.0.0.1"
OSC_PORT = 7000

CAMERA_INDEX = 0
MAX_HANDS = 2

FIST_DISTANCE_THRESHOLD = 0.12      # fingertip-to-palm distance below this = closed
TEMPLE_TOUCH_THRESHOLD = 0.08       # fingertip-to-temple distance below this = touching

# MediaPipe hand landmark indices
WRIST = 0
FINGERTIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_MCPS = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}  # knuckle bases, used for fist check

# Face mesh landmark indices (subset, enough for a visor overlay + temple proximity)
# Left/right here are from the viewer's perspective looking at the screen.
FACE_LEFT_EYE_OUTER = 33
FACE_LEFT_EYE_INNER = 133
FACE_RIGHT_EYE_OUTER = 263
FACE_RIGHT_EYE_INNER = 362
FACE_NOSE_BRIDGE = 6
FACE_LEFT_TEMPLE = 234
FACE_RIGHT_TEMPLE = 454

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh

hands = mp_hands.Hands(
    max_num_hands=MAX_HANDS,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

osc = SimpleUDPClient(OSC_IP, OSC_PORT)
cap = cv2.VideoCapture(CAMERA_INDEX)

# previous fingertip positions + timestamp, per hand slot, for velocity calc
_prev_tip_pos = {0: {}, 1: {}}
_prev_time = {0: None, 1: None}


def dist(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def compute_fingertip_velocities(hand_index, landmarks, now):
    """Returns [index_v, middle_v, ring_v, pinky_v] in normalized units/sec."""
    velocities = []
    prev_time = _prev_time[hand_index]
    dt = (now - prev_time) if prev_time else None

    for name, idx in FINGERTIPS.items():
        tip = landmarks[idx]
        prev = _prev_tip_pos[hand_index].get(name)
        if prev is not None and dt and dt > 0:
            v = dist(tip, prev) / dt
        else:
            v = 0.0
        velocities.append(v)
        _prev_tip_pos[hand_index][name] = tip

    _prev_time[hand_index] = now
    return velocities


def is_fist(landmarks):
    """Closed if all four fingertips are close to their own MCP knuckle."""
    wrist = landmarks[WRIST]
    closed_count = 0
    for name, tip_idx in FINGERTIPS.items():
        mcp_idx = FINGER_MCPS[name]
        if dist(landmarks[tip_idx], landmarks[mcp_idx]) < FIST_DISTANCE_THRESHOLD:
            closed_count += 1
    return closed_count >= 3  # allow one finger of tolerance


def send_hand_absent(hand_index):
    osc.send_message(f"/hand/{hand_index}/present", 0.0)


def send_face_absent():
    osc.send_message("/face/present", 0.0)
    osc.send_message("/face/temple_touch", 0.0)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
print(f"Streaming MediaPipe data to {OSC_IP}:{OSC_PORT} — press 'q' in the preview window to quit.")

try:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            continue

        now = time.time()
        frame = cv2.flip(frame, 1)  # mirror for a natural selfie-view
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hand_results = hands.process(rgb)
        face_results = face_mesh.process(rgb)

        # ---- Hands ----
        detected_hand_slots = set()
        if hand_results.multi_hand_landmarks:
            for i, hand_landmarks in enumerate(hand_results.multi_hand_landmarks[:MAX_HANDS]):
                lm = hand_landmarks.landmark
                detected_hand_slots.add(i)

                handedness = "Unknown"
                if hand_results.multi_handedness and i < len(hand_results.multi_handedness):
                    handedness = hand_results.multi_handedness[i].classification[0].label

                osc.send_message(f"/hand/{i}/present", 1.0)
                osc.send_message(f"/hand/{i}/handedness", handedness)

                flat_landmarks = []
                for point in lm:
                    flat_landmarks.extend([point.x, point.y, point.z])
                osc.send_message(f"/hand/{i}/landmarks", flat_landmarks)

                velocities = compute_fingertip_velocities(i, lm, now)
                osc.send_message(f"/hand/{i}/fingertip_velocity", velocities)

                fist = 1.0 if is_fist(lm) else 0.0
                osc.send_message(f"/hand/{i}/fist", fist)

                palm = lm[WRIST]
                osc.send_message(f"/hand/{i}/palm_center", [palm.x, palm.y, palm.z])

                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

        for slot in range(MAX_HANDS):
            if slot not in detected_hand_slots:
                send_hand_absent(slot)

        # ---- Face ----
        temple_touch = 0.0
        if face_results.multi_face_landmarks:
            face_lm = face_results.multi_face_landmarks[0].landmark
            osc.send_message("/face/present", 1.0)

            visor_points = [
                face_lm[FACE_LEFT_EYE_OUTER],
                face_lm[FACE_LEFT_EYE_INNER],
                face_lm[FACE_NOSE_BRIDGE],
                face_lm[FACE_RIGHT_EYE_INNER],
                face_lm[FACE_RIGHT_EYE_OUTER],
            ]
            flat_visor = []
            for p in visor_points:
                flat_visor.extend([p.x, p.y, p.z])
            osc.send_message("/face/visor_landmarks", flat_visor)

            # temple touch: check any detected fingertip against either temple
            if hand_results.multi_hand_landmarks:
                left_temple = face_lm[FACE_LEFT_TEMPLE]
                right_temple = face_lm[FACE_RIGHT_TEMPLE]
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    tip = hand_landmarks.landmark[FINGERTIPS["index"]]
                    if (
                        dist(tip, left_temple) < TEMPLE_TOUCH_THRESHOLD
                        or dist(tip, right_temple) < TEMPLE_TOUCH_THRESHOLD
                    ):
                        temple_touch = 1.0
                        break

            osc.send_message("/face/temple_touch", temple_touch)
        else:
            send_face_absent()

        cv2.imshow("X-Men Filters — MediaPipe preview (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    face_mesh.close()