# State Definitions

from enum import Enum, auto
import time
import cv2
import threading
import numpy as np

from line_following import (
     observe,
     control,
     debug_image,
     LOST_COAST_SEC,
     DISPLAY_FPS,
    MAX_MOTOR,
)

from junction_turns import (
    new_turn_state,
    reset_turn,
    turn_step,
    track_continues_ahead,
    MAX_COMMAND,
    TurnRequest,
    draw_junction_debug,
    junction_status,
 )
 

class RobotState(Enum):
    """High-level states of the robot controller."""

    LINE_FOLLOWING = auto()
    SCENARIO_DETECTION = auto()
    TURNING = auto()

    OBSTACLE_STOP = auto()
    RED_STOP = auto()
    FAULT = auto()

# Initialise FSM state
# Initial state of the robot
INITIAL_STATE = RobotState.LINE_FOLLOWING

# Current state of the FSM
current_state = INITIAL_STATE


# Define FSM events


class RobotEvent(Enum):
    """Events that can trigger FSM transitions."""

    # Navigation events
    GREEN_DETECTED = auto()
    SCENARIO_IDENTIFIED = auto()
    INVALID_SCENARIO = auto()
    TURN_COMPLETE = auto()

    # Safety events
    OBSTACLE_DETECTED = auto()
    OBSTACLE_CLEARED = auto()
    RED_PATCH_DETECTED = auto()

    # System events
    CRITICAL_FAULT = auto()
    AUTHORIZED_RESET = auto()
    NAVIGATION_ABORTED = auto()     # STOP pressed during scenario detection / turning


# Define the transition table

TRANSITIONS = {
    RobotState.LINE_FOLLOWING: {
        RobotEvent.GREEN_DETECTED: RobotState.SCENARIO_DETECTION,
        RobotEvent.OBSTACLE_DETECTED: RobotState.OBSTACLE_STOP,
        RobotEvent.RED_PATCH_DETECTED: RobotState.RED_STOP,
        RobotEvent.CRITICAL_FAULT: RobotState.FAULT,
    },

    RobotState.SCENARIO_DETECTION: {
        RobotEvent.SCENARIO_IDENTIFIED: RobotState.TURNING,
        RobotEvent.INVALID_SCENARIO: RobotState.LINE_FOLLOWING,
        RobotEvent.NAVIGATION_ABORTED: RobotState.LINE_FOLLOWING,
        RobotEvent.OBSTACLE_DETECTED: RobotState.OBSTACLE_STOP,
        RobotEvent.RED_PATCH_DETECTED: RobotState.RED_STOP,
        RobotEvent.CRITICAL_FAULT: RobotState.FAULT,
    },

    RobotState.TURNING: {
        RobotEvent.TURN_COMPLETE: RobotState.LINE_FOLLOWING,
        RobotEvent.NAVIGATION_ABORTED: RobotState.LINE_FOLLOWING,
        RobotEvent.OBSTACLE_DETECTED: RobotState.OBSTACLE_STOP,
        RobotEvent.RED_PATCH_DETECTED: RobotState.RED_STOP,
        RobotEvent.CRITICAL_FAULT: RobotState.FAULT,
    },

    RobotState.OBSTACLE_STOP: {
        RobotEvent.OBSTACLE_CLEARED: RobotState.LINE_FOLLOWING,
        RobotEvent.RED_PATCH_DETECTED: RobotState.RED_STOP,
        RobotEvent.CRITICAL_FAULT: RobotState.FAULT,
    },

    RobotState.RED_STOP: {
        RobotEvent.AUTHORIZED_RESET: RobotState.LINE_FOLLOWING,
        RobotEvent.CRITICAL_FAULT: RobotState.FAULT,
    },

    RobotState.FAULT: {
        RobotEvent.AUTHORIZED_RESET: RobotState.LINE_FOLLOWING,
    },
}

# States in which the motors must never move
STOPPED_STATES = {
    RobotState.RED_STOP,
    RobotState.OBSTACLE_STOP,
    RobotState.FAULT,
}

 


# RobotStateMachine class

class RobotStateMachine:
    """Coordinates robot states and event-driven transitions."""

    def __init__(self, initial_state=RobotState.LINE_FOLLOWING):
        self.current_state = initial_state
        self.previous_state = None
        self.last_event = None
        
        # Motor control (owned by the FSM)
        self._motor_lock = threading.Lock()
        self.enabled = False          # START enables, STOP disables

        self.context = {
            # Scenario planning
            #"scenario": None,
            "turn_request": None,
            "turn": new_turn_state(),        # junction library memory

            # Runtime resources â€” assigned during initialization
            "camera": None,
            "robot": None,
            "preview": None,
            "mask_preview": None,
            "junction_preview": None,
            "status": None,
            "jpeg_encoder": None,

            # Persistent line-following values
            "last_x": None,
            "last_steer": 0.0,
            "last_seen": None,
            "last_applied": (0.0, 0.0),
            "last_display": 0.0,
        }

    def transition(self, event):
        """Transition to the next state if the event is permitted."""

        allowed_transitions = TRANSITIONS.get(self.current_state, {})

        if event not in allowed_transitions:
            return False

        next_state = allowed_transitions[event]
        
        self.previous_state = self.current_state
        self.last_event = event
        self.current_state = next_state

        return True

    def run_current_state(self):
        """Execute the handler for the current state."""
        handler = STATE_HANDLERS[self.current_state]
        handler(self)

    def process_event(self, event):
        """Process an event and run the resulting state's handler."""
        transitioned = self.transition(event)

        if transitioned:
            print(
                f"{self.previous_state.name} --{event.name}--> "
                f"{self.current_state.name}"
            )
            self.run_current_state()
        else:
            print(
                f"Event {event.name} is not allowed in "
                f"{self.current_state.name}"
            )

        return transitioned
    
     # ---------------- Motor control ----------------

    def enable(self):
        """Allow motor commands (called by START)."""
        self.enabled = True

    def disable(self):
        """Block motor commands and stop the motors (called by STOP)."""
        self.enabled = False
        self.stop_motors()

    def stop_motors(self):
        """Set both motors to zero, in any state."""
        robot = self.context["robot"]
        with self._motor_lock:
            if robot is not None:
                robot.set_motors(0.0, 0.0)
            self.context["last_applied"] = (0.0, 0.0)

    def drive(self, left, right, manoeuvre=False):
        """
        Send a wheel command, limited by the current state.
          manoeuvre=False: line following, 0 ... MAX_MOTOR
          manoeuvre=True : junction manoeuvre in TURNING, -MAX_COMMAND ... +MAX_COMMAND
          disabled or in a stopped state: always 0
        The command actually sent is stored in context["last_applied"]
        (the junction odometry relies on this).
        """
        if not self.enabled or self.current_state in STOPPED_STATES:
            left = right = 0.0
        elif manoeuvre and self.current_state == RobotState.TURNING:
            left = float(np.clip(left, -MAX_COMMAND, MAX_COMMAND))
            right = float(np.clip(right, -MAX_COMMAND, MAX_COMMAND))
        else:
            left = float(np.clip(left, 0.0, MAX_MOTOR))
            right = float(np.clip(right, 0.0, MAX_MOTOR))

        robot = self.context["robot"]
        with self._motor_lock:
            if robot is not None:
                robot.set_motors(left, right)
            self.context["last_applied"] = (left, right)
        return left, right


    
 # State Handlers
 
# ---------------- Shared helpers ----------------

def sense(fsm):
    """
    Grab ONE camera frame and observe the line on it.
    Red is checked first: if red is visible, RED_STOP is entered
    (motors stop immediately) and (None, None) is returned.
    Otherwise returns (frame, obs). Every library uses this same frame,
    so a frame is never grabbed twice in one cycle.
    """
    ctx = fsm.context
    frame = ctx["camera"].value.copy()
    obs = observe(frame, previous_x=ctx["last_x"])

    if red_patch_visible(frame, obs):
        fsm.process_event(RobotEvent.RED_PATCH_DETECTED)
        return None, None

    return frame, obs


def show(fsm, obs, left, right, mode):
    """Refresh the widgets at the existing display rate (DISPLAY_FPS)."""
    ctx = fsm.context
    now = time.monotonic()
    
    if now - ctx["last_display"] < 1.0 / DISPLAY_FPS:
        return
    ctx["last_display"] = now

    ctx["preview"].value = ctx["jpeg_encoder"](
        debug_image(obs, left, right, mode)
    )
    ctx["mask_preview"].value = ctx["jpeg_encoder"](
        cv2.cvtColor(obs["mask"], cv2.COLOR_GRAY2BGR)
    )
    
    junction_img = draw_junction_debug(ctx["turn"])
    if junction_img is not None and ctx["junction_preview"] is not None:
        ctx["junction_preview"].value = ctx["jpeg_encoder"](junction_img)
        
    ctx["status"].value = (
        f"<b>{mode}</b> | {obs['method']} | "
        f"left {left:.3f}, right {right:.3f} | "
        f"{junction_status(ctx['turn'])}"
    )


def follow_line(fsm, obs, label=None):
    """
    One line-following update on an already observed frame
    (the original line_following_handler logic).
    label: optional text shown before the mode in the status line,
    e.g. "SCENARIO DETECTION".
    """
    ctx = fsm.context
    now = time.monotonic()

    # Recover the values retained from the previous cycle.
    last_x = ctx["last_x"]
    last_steer = ctx["last_steer"]
    last_seen = ctx["last_seen"]
    last_applied = ctx["last_applied"]

    if obs["has_line"]:
        last_seen = now
        last_x = float(obs["near"][0])

        turn = ctx["turn"]
        result = turn.get("result")

        straight_priority = (
            turn["phase"] == "TRACK"
            and result is not None
            and result["event"] == "STRAIGHT"
            and result["vline"] is not None
            and track_continues_ahead(result)
        )

        steering_obs = obs
        if straight_priority:
            # Follow the incoming line, ignoring the sideways branch.
            target = np.array([
                obs["near"][0],
                max(0.0, obs["near"][1] - 35.0)
            ])
            steering_obs = dict(obs, target=target)

        left, right, last_steer, angle = control(
            steering_obs,
            last_steer,
        )
        mode = "STRAIGHT PRIORITY" if straight_priority else "FOLLOWING"

    elif last_seen is not None and now - last_seen < LOST_COAST_SEC:
        # Preserve the original short-dropout behavior.
        left = last_applied[0] * 0.78
        right = last_applied[1] * 0.78
        mode = "REACQUIRING"

    else:
        left = right = 0.0
        last_steer *= 0.8
        mode = "WAITING FOR LINE"

    # Retain values for the next FSM cycle.
    ctx["last_x"] = last_x
    ctx["last_steer"] = last_steer
    ctx["last_seen"] = last_seen

    # drive() limits the command for the current state and
    # stores what was actually sent in ctx["last_applied"].
    left, right = fsm.drive(left, right)

    show(fsm, obs, left, right, mode if label is None else f"{label} | {mode}")

def switch_state(fsm, event):
    """
    Navigation transition: change state now, but run the new state's
    handler on the NEXT frame (unlike process_event, which runs it
    immediately). Prevents one camera frame from being processed twice.
    """
    if fsm.transition(event):
        print(f"{fsm.previous_state.name} --{event.name}--> {fsm.current_state.name}")
        return True
    return False



# State Handlers

def stop_for_unimplemented_state(fsm):
    """Keep motors stopped until non-line-following behaviors are implemented."""
    fsm.stop_motors()

def line_following_handler(fsm):
    """Follow the line and watch for a junction."""
    ctx = fsm.context
    turn = ctx["turn"]

    # A turn that was interrupted earlier (red / obstacle / fault / STOP):
    # throw it away and start watching fresh.
    if turn["phase"] != "WATCH":
        reset_turn(turn)

    frame, obs = sense(fsm)
    if frame is None:          # red seen: RED_STOP already entered and stopped
        return
    
    turn_step(turn, frame, ctx["last_applied"])   # WATCH: only looks, never drives
    follow_line(fsm, obs)
    
    # A junction came into view: collect sightings in SCENARIO_DETECTION.
    if turn["phase"] == "TRACK":
        switch_state(fsm, RobotEvent.GREEN_DETECTED)


def scenario_detection_handler(fsm):
    """Keep following the line while the junction is in view."""
    ctx = fsm.context
    turn = ctx["turn"]

    frame, obs = sense(fsm)
    if frame is None:
        return

    turn_step(turn, frame, ctx["last_applied"])   # collects sightings; decides at exit
    follow_line(fsm, obs, "SCENARIO DETECTION")

    if turn["phase"] == "DRIVE":                  # junction left the bottom of the image
        ctx["turn_request"] = TurnRequest[turn["event"]]
        print("Turn request:", ctx["turn_request"].name)
        switch_state(fsm, RobotEvent.SCENARIO_IDENTIFIED)

    elif turn["phase"] == "WATCH":                # junction lost, or a plain corner
        switch_state(fsm, RobotEvent.INVALID_SCENARIO)

def turning_handler(fsm):
    """Drive onto the junction, stop, spin until the line is found."""
    ctx = fsm.context
    turn = ctx["turn"]

    frame, obs = sense(fsm)
    if frame is None:
        return

    command = turn_step(turn, frame, ctx["last_applied"])

    # None = turn finished (line found, or STRAIGHT driven through):
    # hand back to the line follower.
    if command is None:
        ctx["turn_request"] = None
        ctx["last_x"] = None          # the old line position means nothing after a turn
        ctx["last_steer"] = 0.0
        follow_line(fsm, obs)
        switch_state(fsm, RobotEvent.TURN_COMPLETE)
        return

    # DRIVE / PAUSE / SPIN: the library drives (a wheel may reverse in a spin).
    left, right = fsm.drive(command[0], command[1], manoeuvre=True)
    show(fsm, obs, left, right, f"TURNING ({turn['phase']}, {turn['event']})")


def obstacle_stop_handler(fsm):
    """Stop the motors and manage obstacle recovery."""
    fsm.stop_motors()



def red_patch_visible(frame, obs=None):
    """Detect red only near the virtual stopping line on the path."""

    RED_STOP_ROW = 220        # Calibrate for desired stopping distance
    BAND_HALF_HEIGHT = 8
    CORRIDOR_HALF_WIDTH = 65

    img = cv2.resize(
        frame, (320, 240),
        interpolation=cv2.INTER_AREA
    )
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Reject weakly saturated reddish floor.
    red1 = cv2.inRange(
        hsv, (0, 120, 60), (12, 255, 255)
    )
    red2 = cv2.inRange(
        hsv, (168, 120, 60), (179, 255, 255)
    )
    mask = cv2.bitwise_or(red1, red2)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (3, 3)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    # Predict where the black-line path crosses the stopping row.
    track_x = 160

    if obs is not None and obs["has_line"]:
        route = obs["route"]

        if len(route) > 0:
            point = min(
                route,
                key=lambda p: abs(p[1] - RED_STOP_ROW)
            )

            if abs(point[1] - RED_STOP_ROW) <= 35:
                track_x = int(point[0])
            else:
                track_x = int(obs["target"][0])

    # Inspect only a small region ahead along the path.
    x0 = max(0, track_x - CORRIDOR_HALF_WIDTH)
    x1 = min(320, track_x + CORRIDOR_HALF_WIDTH)
    y0 = max(0, RED_STOP_ROW - BAND_HALF_HEIGHT)
    y1 = min(240, RED_STOP_ROW + BAND_HALF_HEIGHT)

    region = mask[y0:y1, x0:x1]

    # Require a substantial connected red patch.
    count, _, stats, _ = (
        cv2.connectedComponentsWithStats(region, 8)
    )

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area >= 180 and w >= 25 and h >= 5:
            return True

    return False


def red_stop_handler(fsm):
    """Stop and hold at the red ground marker."""
    ctx = fsm.context

    # Directly stop both motors.
    fsm.stop_motors()        # also clears last_applied

    # Update the user interface.
    if ctx["status"] is not None:
        ctx["status"].value = (
            "<b>RED STOP DETECTED</b> | "
            "Motors stopped."
        )

def fault_handler(fsm):
    """Stop the motors and manage fault recovery."""
    stop_for_unimplemented_state(fsm)


STATE_HANDLERS = {
    RobotState.LINE_FOLLOWING: line_following_handler,
    RobotState.SCENARIO_DETECTION: scenario_detection_handler,
    RobotState.TURNING: turning_handler,
    RobotState.OBSTACLE_STOP: obstacle_stop_handler,
    RobotState.RED_STOP: red_stop_handler,
    RobotState.FAULT: fault_handler,
}