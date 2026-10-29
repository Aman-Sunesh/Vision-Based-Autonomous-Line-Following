import time
import cv2
import numpy as np
from enum import Enum, auto


class TurnRequest(Enum):
    """Manoeuvres this library can execute.
    Names match the strings used inside the library (turn["event"]),
    so TurnRequest[turn["event"]] converts directly."""
    
    RIGHT = auto()
    LEFT = auto()
    U_TURN = auto()
    STRAIGHT = auto()
    
# ============================================================
# TUNING (the only values meant to be adjusted)
# ============================================================
EXIT_TO_TURN_CM      = 5.0   # after the junction leaves the bottom of the image, drive this far,
                              # then stop and spin. Tune by watching where the robot spins;
                              # re-tune if the camera angle changes.
MANOEUVRE_SPEED_CM_S = 12.0   # speed for that drive and for the spin
MIN_SIGHTINGS        = 2      # frames a green square must be seen before its side counts
TURN_TIMEOUT_S       = 5.0    # safety: stop spinning if no line is found in this time



# Motor command ↔ real speed (velocity polynomial)
SPEED_POLY_COEFFS = [-138.357, 203.106, -8.282]   # measured fit, cm/s (valid 0.10 ... 0.35)
MIN_COMMAND = 0.10                 # below this the robot does not move (bottom of the fit)
MAX_COMMAND = 0.35                 # never command more than this (safety)



# Command to speed
def command_to_speed(command):
    if abs(command) < MIN_COMMAND:
        return 0.0
    sign = 1.0 if command >= 0 else -1.0
    return sign * float(np.polyval(SPEED_POLY_COEFFS, abs(command)))

# Speed to command
_COMMAND_TABLE = np.linspace(MIN_COMMAND, MAX_COMMAND, 501)
_SPEED_TABLE = np.array([command_to_speed(c) for c in _COMMAND_TABLE])

def speed_to_command(speed):
    if speed == 0:
        return 0.0
    sign = 1.0 if speed >= 0 else -1.0
    command = float(np.interp(abs(speed), _SPEED_TABLE, _COMMAND_TABLE))
    return sign * command


# Camera Image preparation
FRAME_W, FRAME_H = 640, 480

camera_matrix = np.array([
    [305.54279705,   0.0,          317.35595633],
    [0.0,            303.97386435, 262.21404665],
    [0.0,              0.0,          1.0]
], dtype=np.float64)

dist_coeffs = np.array([
    [-0.33035843, 0.11712218, 0.00163492, 0.00171587, -0.01909521]
], dtype=np.float64)

map1, map2 = cv2.initUndistortRectifyMap(
    camera_matrix, dist_coeffs, None, camera_matrix,
    (FRAME_W, FRAME_H), cv2.CV_16SC2)


def prepare_frame(frame):
    if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    return cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)



# Green detection and Scenario classification

GREEN_LOWER = np.array([35, 70, 50], dtype=np.uint8)
GREEN_UPPER = np.array([90, 255, 255], dtype=np.uint8)
GREEN_MIN_AREA = 80
GREEN_MAX_AREA = 5000
GREEN_MIN_ASPECT = 0.55
GREEN_MAX_ASPECT = 1.80
GREEN_MIN_SOLIDITY = 0.70
GREEN_ROI_TOP = 0.25
GREEN_ROI_BOTTOM = 0.92

# --- Track (black line) settings used by the classification ---
BLACK_V_MAX = 100          # pixel counts as black tape if its brightness (HSV V) is below
                           # this (or below the Otsu threshold, whichever is lower).
                           # Green squares are bright in V, so they are not counted as tape.
HLINE_MIN_ROW_FRAC = 0.25  # a row belongs to the horizontal line if at least 25% of
                           # its width is black tape
HLINE_MIN_ROWS = 3         # horizontal line must be at least this many rows thick


# --- "Line ahead" check used while spinning ---
LINE_AHEAD_BAND = (0.80, 0.95)   # rows checked, as fractions of image height
LINE_AHEAD_MIN_FILL = 0.3        # a column counts as tape if this fraction of the band is dark
LINE_AHEAD_HALF_WIDTH = 0.25     # line counts as "ahead" within ±25% of image width of the centre




def detect_green_markers(frame):
    H, W = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)

    roi = np.zeros_like(mask)
    roi[int(GREEN_ROI_TOP*H):int(GREEN_ROI_BOTTOM*H), :] = 255
    mask = cv2.bitwise_and(mask, roi)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8)
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    markers = []

    for c in contours:
        area = cv2.contourArea(c)
        if not (GREEN_MIN_AREA <= area <= GREEN_MAX_AREA):
            continue

        x, y, w, h = cv2.boundingRect(c)
        if w <= 0 or h <= 0:
            continue

        aspect = w / float(h)
        if not (GREEN_MIN_ASPECT <= aspect <= GREEN_MAX_ASPECT):
            continue

        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area <= 0:
            continue

        solidity = area / hull_area
        if solidity < GREEN_MIN_SOLIDITY:
            continue

        M = cv2.moments(c)
        if M["m00"] == 0:
            continue

        markers.append({
            "x": float(M["m10"] / M["m00"]),
            "y": float(M["m01"] / M["m00"]),
            "bbox": (int(x), int(y), int(w), int(h)),
            "area": float(area)
        })

    markers.sort(key=lambda m: m["area"], reverse=True)
    # UPDATED: return ALL markers (was markers[:2]). At a crossing there can be
    # squares above AND below the horizontal line; the classifier picks the ones below.
    return markers, mask

def track_mask(frame, green_mask):
    """
    Black tape mask (white = tape). Uses brightness (HSV V), so green squares,
    which are bright, are not mistaken for tape. Green pixels are also removed
    explicitly, so the squares never shift the estimated line position.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = cv2.GaussianBlur(hsv[:, :, 2], (5, 5), 0)
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(v, min(float(t), BLACK_V_MAX), 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask[cv2.dilate(green_mask, np.ones((7, 7), np.uint8)) > 0] = 0
    return mask

def find_horizontal_line(mask):
    """
    The junction's horizontal line nearest the robot: rows where at least
    HLINE_MIN_ROW_FRAC of the width is tape, at least HLINE_MIN_ROWS thick.
    Searched down to the bottom of the image, so we can see the junction
    leave the frame. Returns {"top", "bottom", "y"} in pixels, or None.
     """

    H, W = mask.shape
    y0 = int(GREEN_ROI_TOP * H)
    frac = (mask[y0:] > 0).mean(axis=1)
    rows = np.flatnonzero(frac >= HLINE_MIN_ROW_FRAC) + y0
    if len(rows) == 0:
        return None
    bands = np.split(rows, np.where(np.diff(rows) > 2)[0] + 1)
    bands = [b for b in bands if len(b) >= HLINE_MIN_ROWS]
    if not bands:
        return None
    band = max(bands, key=lambda b: b[-1])          # lowest band = nearest junction
    return {"top": int(band[0]), "bottom": int(band[-1]), "y": float(band.mean())}


def vertical_line_fit(mask, hline):
    """
    Follows the vertical track line from the bottom of the image up to the
    horizontal line and fits a straight line x = a*y + b through it, so the
    line position can be read at any marker height (also when the line is tilted).
    Returns (a, b), or None if too little of the line is visible.
    """
    H, W = mask.shape
    pts, last_x = [], W / 2.0                      # robot starts on the line
    for y in range(H - 1, hline["bottom"] + 3, -4):
        xs = np.flatnonzero(mask[y] > 0)
        if len(xs) == 0:
            continue
        runs = np.split(xs, np.where(np.diff(xs) > 1)[0] + 1)
        centres = [r.mean() for r in runs if len(r) >= 3]
        if not centres:
            continue
        x = min(centres, key=lambda c: abs(c - last_x))   # stay on the same line
        pts.append((x, y))
        last_x = x
    if len(pts) < 3:
        return None
    pts = np.array(pts)
    a, b = np.polyfit(pts[:, 1], pts[:, 0], 1)
    return float(a), float(b)

def classify_green_event(frame, markers, green_mask):
    """
    Rules:
      - only green squares BELOW the horizontal line count (nearer the robot)
      - below + left of the vertical line   -> LEFT
      - below + right of the vertical line  -> RIGHT
      - below on both sides                 -> U_TURN
      - junction but no squares below       -> STRAIGHT
      - no junction (no horizontal line)    -> NONE
    Returns a dict with the event plus the details used, for debugging.
    """
    H, W = frame.shape[:2]
    mask = track_mask(frame, green_mask)
    hline = find_horizontal_line(mask)

    result = {"event": "NONE", "hline": hline, "vline": None,
              "below": [], "ignored": list(markers), "track_mask": mask}
    if hline is None:
        return result

    fit = vertical_line_fit(mask, hline)
    result["vline"] = fit
    line_x = (lambda y: fit[0] * y + fit[1]) if fit else (lambda y: W / 2.0)

    below = [m for m in markers if m["y"] > hline["y"]]
    result["below"] = below
    result["ignored"] = [m for m in markers if m["y"] <= hline["y"]]

    left = any(m["x"] < line_x(m["y"]) for m in below)
    right = any(m["x"] > line_x(m["y"]) for m in below)

    if left and right:
        result["event"] = "U_TURN"
    elif left:
        result["event"] = "LEFT"
    elif right:
        result["event"] = "RIGHT"
    else:
        result["event"] = "STRAIGHT"
    return result


def classify_frame(frame):
    """Detect the green squares and classify one frame."""
    markers, green_mask = detect_green_markers(frame)
    return classify_green_event(frame, markers, green_mask)

def track_continues_ahead(result):
    hline, fit, mask = result["hline"], result["vline"], result["track_mask"]
    if hline is None:
        return False
    W = mask.shape[1]
    y_top = max(0, hline["top"] - 30)       # look in the 30 rows above the line
    y_bottom = max(0, hline["top"] - 4)
    if y_bottom <= y_top:
        return False
    x = fit[0] * hline["y"] + fit[1] if fit else W / 2.0
    x0, x1 = int(max(0, x - 25)), int(min(W, x + 25))
    patch = mask[y_top:y_bottom, x0:x1]
    return patch.size > 0 and (patch > 0).mean() > 0.15

def line_ahead(frame):
    """
    Is a track line crossing the bottom of the image near the middle?
    Used during the spin: True when the robot faces a line.
    """
    _, green_mask = detect_green_markers(frame)
    mask = track_mask(frame, green_mask)
    H, W = mask.shape
    band = mask[int(LINE_AHEAD_BAND[0] * H):int(LINE_AHEAD_BAND[1] * H)]
    columns = np.flatnonzero((band > 0).mean(axis=0) > LINE_AHEAD_MIN_FILL)
    if len(columns) == 0:
        return False
    runs = np.split(columns, np.where(np.diff(columns) > 1)[0] + 1)
    return any(abs(r.mean() - W / 2.0) < LINE_AHEAD_HALF_WIDTH * W
               for r in runs if len(r) >= 3)

def junction_position(result, W):
    """
    (u, v) pixel of the junction centre: the horizontal line's height (v),
    and where the vertical line crosses it (u; image middle if the vertical
    line can't be fitted). None if no junction is in view.
    """
    hline, fit = result["hline"], result["vline"]
    if hline is None:
        return None
    v = hline["y"]
    u = fit[0] * v + fit[1] if fit else W / 2.0
    return float(u), float(v)

def straight_command(speed_cm_s):
    c = speed_to_command(speed_cm_s)
    return c, c

def spin_command(direction, wheel_speed_cm_s):
    c = speed_to_command(wheel_speed_cm_s)
    if direction == "LEFT":
        return -c, c
    return c, -c

def forward_cm(command, dt):
    """
    Distance driven in dt seconds with the (left, right) command that was sent.
    Forward speed = average of the two wheels' real speeds (measured speed fit).
    """
    return 0.5 * (command_to_speed(command[0]) + command_to_speed(command[1])) * dt



# ============================================================
# Turn handler: fixed values (not tuning; named for debugging)
# ============================================================
EXIT_ZONE_TOP        = 0.75   # junction last seen below 75% of image height = left through the bottom
EXIT_ZONE_HALF_WIDTH = 0.35   # ... and within ±35% of image width of the centre (not at a side)
TRACK_MAX_MISSED     = 3      # frames the junction may vanish elsewhere before it counts as lost
PAUSE_S              = 0.3    # stand still this long before spinning
COOLDOWN_S           = 0.20    # ignore junctions this long after one has been handled


# ============================================================
# Turn handler
#   WATCH -> TRACK -> DRIVE -> PAUSE -> SPIN -> DONE (back to WATCH)
#   STRAIGHT: WATCH -> TRACK -> DRIVE -> DONE
# ============================================================
def new_turn_state():
    return {
        "phase": "WATCH",
        "event": "NONE",           # decided turn, set when the junction exits
        "left_seen": 0,            # frames with a square below-left
        "right_seen": 0,           # frames with a square below-right
        "continues": 0,            # frames where the track continued past the junction
        "last_junction": None,     # last (u, v) of the junction centre in the image
        "missed": 0,               # TRACK: frames in a row without the junction
        "travelled_cm": 0.0,       # DRIVE: distance since the junction left the image
        "phase_start": None,       # time the current phase began
        "lines_to_find": 0,        # SPIN: lines still to find (1, or 2 for U-turn)
        "on_line": False,          # SPIN: is a line currently ahead?
        "last_t": None,
        "cooldown_until": 0.0,
        "result": None,            # last classification (for display)
        "frame": None,             # last prepared frame (for draw_junction_debug)
    }


def reset_turn(turn):
    """Back to WATCH; ignore junctions for COOLDOWN_S (the one just handled)."""
    cooldown_until = time.monotonic() + COOLDOWN_S
    turn.clear()
    turn.update(new_turn_state())
    turn["cooldown_until"] = cooldown_until


def record_sighting(turn, result, W):
    """Count what this frame shows about the junction."""
    event = result["event"]
    if event == "U_TURN":
        turn["u_turn_confirmed"] = True
    if event in ("LEFT", "U_TURN"):
        turn["left_seen"] += 1
    if event in ("RIGHT", "U_TURN"):
        turn["right_seen"] += 1
    if track_continues_ahead(result):
        turn["continues"] += 1
    turn["last_junction"] = junction_position(result, W)
    turn["missed"] = 0


def decide(turn):
    """Called when the junction leaves the bottom of the image."""
    if turn.get("u_turn_confirmed", False):
        return "U_TURN"
    left = turn["left_seen"] >= MIN_SIGHTINGS
    right = turn["right_seen"] >= MIN_SIGHTINGS
    if left and right:
        return "U_TURN"
    if left:
        return "LEFT"
    if right:
        return "RIGHT"
    if turn["continues"] >= MIN_SIGHTINGS:
        return "STRAIGHT"
    return None                      # plain corner: nothing to do


def spin_direction(event):
    """LEFT and U_TURN spin left, RIGHT spins right."""
    return "RIGHT" if event == "RIGHT" else "LEFT"


def phase_watch(turn, frame):
    """Line follower drives. Start tracking when a junction comes into view."""
    if time.monotonic() < turn["cooldown_until"]:
        return None
    result = classify_frame(frame)
    turn["result"] = result
    if result["event"] != "NONE":
        turn["phase"] = "TRACK"
        record_sighting(turn, result, frame.shape[1])
    return None


def phase_track(turn, frame, now):
    """Line follower drives. Collect sightings until the junction leaves the frame."""
    H, W = frame.shape[:2]
    result = classify_frame(frame)
    turn["result"] = result

    if result["event"] != "NONE":
        new_pos = junction_position(result, W)
        old_pos = turn["last_junction"]

        # A junction should move DOWN the image as we approach it.
        # A sudden upward jump indicates a different horizontal feature.
        jumped_back = (
            old_pos is not None
            and new_pos is not None
            and old_pos[1] >= EXIT_ZONE_TOP * H
            and new_pos[1] < old_pos[1] - 45
        )

        if not jumped_back:
            record_sighting(turn, result, W)
            return None

        print("Ignoring distant horizontal line; original junction exited")
    # Junction not seen this frame. Did it leave through the bottom, near the middle?
    u, v = turn["last_junction"]
    if v >= EXIT_ZONE_TOP * H and abs(u - W / 2.0) <= EXIT_ZONE_HALF_WIDTH * W:
        event = decide(turn)
        if event is None:
            print("Junction passed: plain corner, nothing to do")
            reset_turn(turn)
            return None
        print("Junction exited:", event,
              "(left %d, right %d)" % (turn["left_seen"], turn["right_seen"]))
        turn["event"] = event
        turn["travelled_cm"] = 0.0
        turn["phase"] = "DRIVE"
        turn["phase_start"] = now
        return None

    # Disappeared elsewhere (side / top): allow a few frames, then give up.
    turn["missed"] += 1
    if turn["missed"] > TRACK_MAX_MISSED:
        print("Junction lost")
        reset_turn(turn)
    return None


def phase_drive(turn, moved_cm, now):
    """Drive straight until the axle is on the junction centre."""
    turn["travelled_cm"] += moved_cm
    if turn["travelled_cm"] < EXIT_TO_TURN_CM:
        return straight_command(MANOEUVRE_SPEED_CM_S)

    if turn["event"] == "STRAIGHT":
        turn["phase"] = "DONE"
        return None
    turn["phase"] = "PAUSE"
    turn["phase_start"] = now
    return (0.0, 0.0)


def phase_pause(turn, frame, now):
    """Stand still for PAUSE_S, then start the spin."""
    if now - turn["phase_start"] < PAUSE_S:
        return (0.0, 0.0)
    turn["lines_to_find"] = 2 if turn["event"] == "U_TURN" else 1
    turn["on_line"] = line_ahead(frame)      # usually True: the line straight ahead
    turn["phase"] = "SPIN"
    turn["phase_start"] = now
    return spin_command(spin_direction(turn["event"]), MANOEUVRE_SPEED_CM_S)


def phase_spin(turn, frame, now):
    """
    Spin until the required number of NEW lines has come into view:
    LEFT / RIGHT: the first one. U_TURN: the second one (the first is the
    side branch of the cross, the second is the line we came in on).
    """
    seen = line_ahead(frame)
    if turn["on_line"] and not seen:
        turn["on_line"] = False                   # left the previous line
    elif not turn["on_line"] and seen:
        turn["on_line"] = True                    # a new line came into view
        turn["lines_to_find"] -= 1
        if turn["lines_to_find"] == 0:
            print("Line found")
            turn["phase"] = "DONE"
            return None

    if now - turn["phase_start"] > TURN_TIMEOUT_S:
        print("Turn timeout: no line found")
        turn["phase"] = "DONE"
        return None
    return spin_command(spin_direction(turn["event"]), MANOEUVRE_SPEED_CM_S)


def turn_step(turn, frame, last_command):
    """
    Call once per frame. Returns a (left, right) command, or None meaning
    "the line follower drives this frame" (WATCH, TRACK, and when finished).
    last_command: the command actually sent last frame (for the DRIVE distance).
    """
    frame = prepare_frame(frame)
    turn["frame"] = frame                 # kept for draw_junction_debug
    now = time.monotonic()
    dt = 0.0 if turn["last_t"] is None else now - turn["last_t"]
    turn["last_t"] = now
    moved_cm = forward_cm(last_command, dt)

    phase = turn["phase"]
    if phase == "WATCH":
        command = phase_watch(turn, frame)
    elif phase == "TRACK":
        command = phase_track(turn, frame, now)
    elif phase == "DRIVE":
        command = phase_drive(turn, moved_cm, now)
    elif phase == "PAUSE":
        command = phase_pause(turn, frame, now)
    elif phase == "SPIN":
        command = phase_spin(turn, frame, now)
    else:
        command = None

    if turn["phase"] == "DONE":
        print("Turn", turn["event"], "done")
        reset_turn(turn)
        return None
    return command




# ============================================================
# Debug display
# ============================================================
def junction_status(turn):
    """One line of text describing what the junction logic is doing."""
    phase, event = turn["phase"], turn["event"]
    if phase == "WATCH":
        return "WATCH | no junction"
    if phase == "TRACK":
        return "TRACK | squares seen: left %d, right %d" % (turn["left_seen"], turn["right_seen"])
    if phase == "DRIVE":
        return "DRIVE %s | %.0f / %.0f cm" % (event, turn["travelled_cm"], EXIT_TO_TURN_CM)
    if phase == "PAUSE":
        return "PAUSE %s | about to spin" % event
    if phase == "SPIN":
        return "SPIN %s | lines to find %d" % (event, turn["lines_to_find"])
    return phase


def draw_junction_debug(turn):
    """
    The undistorted frame with what the junction logic sees, or None
    before the first frame. Lines/boxes are only drawn while the junction
    is in view (WATCH / TRACK); afterwards only the text is updated.
    """
    frame = turn.get("frame")
    if frame is None:
        return None
    img = frame.copy()
    H, W = img.shape[:2]

    # Exit line: the junction must drop below it to count as leaving the bottom
    y_exit = int(EXIT_ZONE_TOP * H)
    cv2.line(img, (0, y_exit), (W - 1, y_exit), (0, 255, 255), 1)

    result = turn["result"]
    if result is not None and turn["phase"] in ("WATCH", "TRACK"):
        hline, fit = result["hline"], result["vline"]
        if hline is not None:
            y = int(hline["y"])
            cv2.line(img, (0, y), (W - 1, y), (0, 0, 255), 2)                  # horizontal: red
        if fit is not None:
            a, b = fit
            cv2.line(img, (int(b), 0), (int(a * (H - 1) + b), H - 1), (255, 0, 0), 2)  # vertical: blue
        for m in result["below"]:                                              # counted: green
            x, y, w, h = m["bbox"]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        for m in result["ignored"]:                                            # ignored: gray
            x, y, w, h = m["bbox"]
            cv2.rectangle(img, (x, y), (x + w, y + h), (160, 160, 160), 2)
        pos = junction_position(result, W)
        if pos is not None:
            cv2.circle(img, (int(pos[0]), int(pos[1])), 8, (255, 0, 255), -1)  # junction: magenta

    # Text panel
    lines = ["PHASE: " + turn["phase"],
             "SQUARES: left %d  right %d" % (turn["left_seen"], turn["right_seen"])]
    if turn["event"] != "NONE":
        lines.append("DECISION: " + turn["event"])
    cv2.rectangle(img, (0, 0), (W - 1, 30 * len(lines) + 10), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, 30 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img
