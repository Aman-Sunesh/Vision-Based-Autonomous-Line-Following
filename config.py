# -------------------------------------------------------------------------
# What this file does:
# Provides shared settings for model lookup, floor projection, route planning,
# wheel control, and stopping. Runtime modules read these values at startup.
# -------------------------------------------------------------------------
"""Only baseline settings. Motor calibration and model settings retained from robot/."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
# Resolve the default relative to this file so launching from another working directory works.
MODEL_DIR = os.environ.get('LINE_MODEL_DIR', os.path.join(HERE, '..', 'robot', 'models'))
MODEL = 'best_combined4'
CAM_W, CAM_H = 640, 480
LINE_CLASS = 0
LINE_CONF = .25
NMS_IOU = .7
MASK_THRESHOLD = .5
ONNX_PROVIDERS = ['CUDAExecutionProvider', 'CPUExecutionProvider']
LF_PROC_W, LF_PROC_H = 320, 240
BASE_MOTOR = .24
MIN_MOVING_MOTOR = .105
FOLLOW_MAX_MOTOR = .17
WHEEL_BASE_CM = 16.8
MAX_COMMAND = .35
MIN_COMMAND = .10
SPEED_POLY_COEFFS = [-138.357, 203.106, -8.282]
PATH_STALE_S = .5
CONTROL_PERIOD_S = .025
CAMERA_START_TIMEOUT_S = 20.
WORKER_START_TIMEOUT_S = 180.
DISPLAY_FPS = 2.
RECORD_FPS = 5.   # preview rate while remote/record exists

# Gap coasting by distance (the old 4 / 9 frame counts covered only ~4 cm at the IPM frame rate).
GAP_COAST_CM = 12.0           # coast straight this far after the line is lost
GAP_COAST_AHEAD_CM = 25.0     # ... this far when a line is seen crossing the bottom of the image ahead
LINE_AHEAD_BAND = (0.80, 0.95)
LINE_AHEAD_MIN_FILL = 0.3
LINE_AHEAD_HALF_WIDTH = 0.25

# ---------------------------------------------------------------------------
# Inverse perspective mapping (IPM) test build.
# Ground frame: X forward, Y left, in cm, origin = midpoint of the wheel axle.
# ---------------------------------------------------------------------------
# Keep the measured floor mapping beside the code so all callers use the same geometry.
IPM_CALIB = os.path.join(HERE, 'ipm_calib.json')   # written by calibrate_ipm.py; overrides the default below
# Lens model (fisheye barrel distortion), 640x480, from the earlier camera calibration (junction_turns.py).
# UNDISTORT=True: every camera px <-> floor cm mapping goes through the lens model first. False = old plain homography.
UNDISTORT = True
# Lateral zero of the floor frame (cm, + = the uncorrected mapping reads a centred line this far LEFT). Static check
# 2026-12-07 (robot_logs/static_centre): robot centred by hand on a straight line; tape at image column 319.5 of 640.
CAM_Y_OFFSET_CM_UNDIST = 1.95
CAM_Y_OFFSET_CM_PLAIN = 1.45
CAM_K = [[305.54279705, 0.0, 317.35595633], [0.0, 303.97386435, 262.21404665], [0.0, 0.0, 1.0]]
CAM_D = [-0.33035843, 0.11712218, 0.00163492, 0.00171587, -0.01909521]
# Official field dimensions (reports/21ES_ClassProject_v3.pdf): the only geometry the rules use.
RULE_MARKER_CM = 2.5        # green intersection marker, 25 x 25 mm (1.5.2)
RULE_TAPE_MAX_CM = 2.0      # black line 1-2 cm wide (1.3.1)
RULE_GAP_MAX_CM = 20.0      # gaps only on straight sections, <= 20 cm (1.3.2)
RULE_STRAIGHT_BEFORE_GAP_CM = 5.0   # at least 5 cm of straight line before each gap (1.3.2)
RULE_TOLERANCE = 0.05       # all measurements +-5% (1.7.5)
PERCEPTION_ERR_CM = 1.0     # floor-position error of squares vs their junction: p90 measured on the layout-2 push (lat 0.9, along 1.4)
PLANNER = 'v2'              # 'v1' = planner.py (rollback), 'v2' = planner2.py (official rules only)
# Classical hole fill (holefill.py): grow the model's bird's-eye mask into adjacent thin dark tape.
LINK_CLOSE_JUNCTIONS = True   # keep the tape between two junctions closer than 2 x NODE_R (planner._close_links)
CLUSTER_MERGE = True          # merge junction candidates whose centres end up closer than the cluster radius (planner.cluster)
HOLE_FILL = True
HOLE_FILL_CM = 4.0          # max growth from the model mask (junction holes are 2-6 cm)
HOLE_FILL_BLACKHAT = 35     # grey levels darker than the local floor
# Rough default pinhole camera, used only when ipm_calib.json is missing. NOT measured.
CAM_HEIGHT_CM = 10.0      # lens height above the floor
CAM_PITCH_DEG = 35.0      # downward tilt of the optical axis
CAM_X_CM = 6.0            # lens position ahead of the axle
CAM_HFOV_DEG = 120.0      # horizontal field of view (the JetBot wide lens also has barrel distortion)
# Bird's-eye grid.
BEV_RES_CM = 37.0 / 240   # cm per bird's-eye pixel: the bird's-eye view is a 320x240 image (robot_tracking frame size)
BEV_X_MIN_CM = 8.0        # nearest visible floor: image bottom ~7.5 cm ahead of the axle (seam measured at 20 cm)
BEV_X_MAX_CM = 45.0       # farthest floor kept; far floor is low resolution in the camera
BEV_Y_HALF_CM = 160 * 37.0 / 240   # +-lateral width kept (320 px wide)
BEV_MIN_AREA_CM2 = 4.0    # ignore smaller mask blobs
# Pure pursuit in cm.
FAST_CONTROL = True        # motor loop re-steers every CONTROL_PERIOD_S on the newest route, moved by odometry (controller_ipm.FastFollower)
# ---- v13 per-wheel odometry calibration (hardware.Motors.apply) ----
# real wheel speed / SPEED_POLY speed, per wheel. Measure (see V13_CHANGELOG "pivot test"): stop the LEFT wheel, run
# the RIGHT at TURN_OUTER_MOTOR until motors.yaw_deg reads 360, measure the real angle A: ODOM_GAIN_RIGHT = A / 360.
# Same with wheels swapped for ODOM_GAIN_LEFT. Every turn end and the line-continuity check rely on this yaw.
# These gains describe the measured speed of each wheel relative to the shared fit.
ODOM_GAIN_LEFT = 0.96          # measured 2026-12-09 (pivot test: ~15 deg short)
ODOM_GAIN_RIGHT = 1.04         # measured 2026-12-09 (pivot test: ~15 deg past)
# ---- v17 caution mode (rt_ipm._caution -> controller_ipm.base_motor / base_look) ----
CAUTION = True               # slow down and aim closer when something is coming; normal speed on plain line
CAUTION_GREEN_CM = 40.0       # ... a green square within this far ahead
CAUTION_BEND_CM = 25.0        # ... or the route bends sharper than CAUTION_BEND_DEG within this far
CAUTION_BEND_DEG = 181.0
CAUTION_HOLD_CM = 20.0        # ... stays on this far after the last such frame (the thing is now in the blind zone)
CAUTION_MOTOR = 0.12         # speed command in caution (= ALLOC_MIN_MOTOR: slowest that still rolls reliably)
CAUTION_LOOKAHEAD_CM = 7.0   # aim point in caution (normal FAST_LOOKAHEAD_CM 16): stays on tight corners / steps
# ---- v16 blind-corner guard (controller_ipm.FastFollower._blind_corner) ----
BLIND_CORNER_GUARD = False    # keep a route whose sharp bend is in the camera's blind zone (new frames misread it)
BLIND_GUARD_CM = 13.0         # ... bend between the axle and this far ahead (view starts 8 cm + junction cut 3.5 cm)
BLIND_GUARD_DEG = 45.0        # ... bend sharper than this
BLIND_AGREE_CM = 3.0          # a new route replaces it only if its first 8 cm lie within this of the kept route
# ---- v12 steering actuation (controller_ipm.allocate_wheels) ----
WHEEL_ALLOC = 'ratio'      # 'ratio' = keep the wheel-speed RATIO (= the curvature) inside the motor limits; 'clamp' = v11
ALLOC_MIN_MOTOR = 0.112    # slowest command a running wheel gets: kept clear of the deadband (0.10-0.108 is unreliable)
ALLOC_PIVOT_ON = 0.065     # 1/cm: asked curvature at which the inner wheel is stopped (pivot, radius WHEEL_BASE/2)
ALLOC_PIVOT_OFF = 0.045    # 1/cm: ... and released again below this (hysteresis: no chatter between modes)
ALLOC_DITHER = False       # v20: curves between radius 31 cm and W/2: pulse the inner wheel at 40 Hz (sigma-delta)
                           # instead of switching drive/pivot on thresholds (real log: stop/start jerks)
ALLOC_SPIN_ON = 0.16       # v18: 1/cm (radius ~6 cm): sharper than the pivot -> rotate in place (SPIN_MOTOR + kick)
ALLOC_SPIN_OFF = 0.12      # ... back to the pivot below this (0 = off: v17)
# Camera exposure -> frame arrival delay that the frame timestamp does not include (nvarguscamerasrc + appsink).
# Used to move each route by the odometry since the real exposure. Measure: wave a hand, compare preview vs reality.
CAMERA_LATENCY_S = 0.06
# ---- v12 marked-turn manoeuvre (controller_ipm.TurnExecutor) ----
TURN_EXECUTOR = True          # False = v11 behaviour (pure pursuit on the remembered turn polyline)
TURN_CONFIRM_FRAMES = 1       # frames of the same decided turn before the motors act (v13: the planner already votes)
TURN_SAME_NODE_CM = 6.0       # sightings closer than this are the same junction
TURN_FREEZE_CM = 13.0         # stop refining the junction position closer than this (its squares leave the view)
TURN_LEAD_CM = 0.5            # start the arc this much early: motor lag + one control period at ~14 cm/s
TURN_START_CM = WHEEL_BASE_CM / 2. + TURN_LEAD_CM   # arc radius W/2 -> start W/2 before the junction centre
TURN_START_MAX_ERR_DEG = 20. # the arc starts only when the robot points along the approach line within this ...
TURN_START_MAX_OFF_CM = 3.0   # ... and is this close to it (else it keeps lining up on the approach line) ...
TURN_LATE_CM = 3.0            # ... but never later than this before the junction centre
TURN_SPIN_CHECK_S = 0.15      # a junction sighting is ignored if the robot turned more than ...
TURN_SPIN_MAX_DEG = 6.0       # ... this in the TURN_SPIN_CHECK_S before the frame (40 deg/s): too blurred in time
TURN_OUTER_MOTOR = 0.14       # outer wheel during the arc (inner wheel stopped); sets only how fast it turns
TURN_HANDOVER_MIN_DEG = 70.   # hand back to line following after this much turn, once a new route is aligned ...
TURN_ALIGN_DEG = 22.          # ... within this heading
TURN_ALIGN_LAT_CM = 3.0       # ... and starting this close to the robot's centreline
# ---- v12 junction decision memory (planner2.Planner2._remembered) ----
DECISION_HEADING_DEG = 45.    # a remembered decision applies only when arriving from the same direction (+- this)
DECISION_OVERRIDE_CM = 12.0   # a remembered STRAIGHT is upgraded to a turn if squares are seen while the junction is at
                              # least this far ahead (square centre 2.25 cm before it -> still fully inside the view)
# ---- v13 junction decision voting (planner2.Planner2._vote) ----
DECISION_VOTING = True        # False = v12 single-frame memory (_remembered)
TURN_VOTES = 2                # frames that must see the same LEFT/RIGHT at a junction before it is a turn
UTURN_VOTES = 3               # ... and for a U-turn (a false U-turn costs the most)
DECISION_VOTE_MAX_CM = 35.0   # votes only from frames where the junction is DECISION_VOTE_MIN_CM..this far ahead
DECISION_VOTE_MIN_CM = 10.5   # v15: squares (2.25 cm before the junction) are still in view down to here (view starts 8 cm)
LATE_VOTE_FRAMES = 2          # v15: a junction seen on at most this many voting frames (first seen late: box area) is
                              # decided by a single turn sighting; one seen on more frames still needs TURN_VOTES
TURN_AFTER_STRAIGHTS = True   # pass the first marked turn to the motors even if unmarked junctions come before it
# ---- v12 line continuity (planner.Planner._continuity_gate) ----
LINE_CONTINUITY = True        # the robot's line in a new frame must start on the route planned in the previous frames
CONTINUITY_GATE_CM = 3.0      # ... within this distance (half tape 1 cm + odometry/IPM error); neighbouring lines are >= ~8 cm
CONTINUITY_MAX_YAW_DEG = 20.0 # ... and not across a turn (odometry yaw error grows with every degree turned)
CONTINUITY_MAX_CM = 12.0      # ... unless no route was planned for this far (line really lost: old behaviour)
POST_TURN_GUARD_CM = 14.0     # after an arc ended without the exit in view: follow the pre-turn plan this far unless the
                              # camera shows a line starting on it (blind box corner just after the junction)
EXIT_PLAN_MAX_CM = 18.0       # ... and only when the exit bends again within this distance of the junction
POST_TURN_GATE_CM = 4.0       # ... 'on it' = within this (odometry yaw error after a 90 deg arc is larger than on a line)
# ---- v14 turn manoeuvre shape ----
TURN_MODE = 'spin'            # 'spin' = drive to the junction centre, rotate in place (v14); 'arc' = v12/v13 W/2 arc
SPIN_START_CM = 0.8           # rotate when the axle is this far before the junction centre (motor lag at ~14 cm/s)
SPIN_MOTOR = 0.15             # wheel command while rotating (one forward, one back) = the team's U-turn spin.
                              # v14 had 0.12: the REVERSING wheel stalled (spin test lost 20%, track: robot drove off)
SPIN_KICK_MOTOR = 0.20        # first SPIN_KICK_S of every rotation: breaks static friction
SPIN_KICK_S = 0.08
SPIN_STAGE1_DEG = 60.         # rotate this far, stop, take a fresh look at the exit line, rotate the measured rest
SPIN_SETTLE_S = 0.05          # the look frame must be captured at least this long after the wheels stopped
SPIN_LOOK_MAX_S = 0.8         # ... and if none arrives within this, finish the rotation on odometry
SPIN_YAW_GAIN = 1.0           # RE-MEASURE with `python3 calibrate_pivot.py spin` (v14's 0.80 was taken at the stalling 0.12)
SPIN_DEG = 90.                # rotation asked for ...
SPIN_EARLY_DEG = 6.           # ... minus this: the robot keeps rotating ~0.06 s after the wheels are told to stop
TURN_ARC_MAX_DEG = 92.        # the arc never turns more than this (odometry yaw) even without a line in view
MOTOR_KEEP_DIFF = False   # raise the outer wheel instead of clamping the inner one: FAILS the connector section in sim_fast; off
FOV_EDGE_CM = 1.5           # v18: a line ending this close to the camera's blind edge leaves the view (no gap jump)
BEV_MEMORY = True           # v18: fill the parts of the bird's-eye view the camera cannot see (curved blind edges) with
                            # the tape seen on earlier frames, moved by odometry (see rt_ipm.RTPipeline._memory)
BEV_MEMORY_MAX_TURN_DEG = 8.  # ... and forget it all when the robot turned more than this since the last frame
UNKNOWN_BEND_CM = 2.5       # v18: a route bend this close to floor not seen (now or recently) ends the route there
UNKNOWN_BEND_DEG = 50.      # ... bends sharper than this
ROTATING_DEG = 10.          # v18: robot turned more than this since the previous frame = rotating ...
ROTATING_CROSS_DEG = 80.    # ... then only tape at >= this to the heading is a crossing line (else: its own line)
BEV_MEMORY_FRAMES = 6       # forget a remembered pixel after this many frames without the camera confirming it
SHARP_ONLY_NEAR_GREEN = True  # v19: rotation in place (ALLOC_SPIN) and CORNER_SPIN only in careful mode (green near):
                            # plain line drives like v17 (real run of v18: twitches on plain line)
CORNER_SPIN = True          # v18 option: an unmarked sharp bend is driven like a marked turn (approach, rotate, look)
CORNER_SPIN_MIN_DEG = 60.   # bend (direction 2-6 cm before vs 2-CORNER_SPIN_OUT_CM after) at least this
CORNER_SPIN_MAX_BEND_DEG = 135.  # ... and at most this (sharper = a route hook / dash artefact; zigzag ~120)
CORNER_SPIN_OUT_CM = 4.5    # ... exit leg measured 2..this far after it (the view edge often cuts it short)
CORNER_SPIN_SEE_CM = 24.    # look for it this far along the route
CORNER_SPIN_MAX_DEG = 15.   # corner sightings still used while rotating up to this per TURN_SPIN_CHECK_S
CORNER_SPIN_EXIT_PLAN = True  # after a corner rotation, follow the pre-turn plan if it bends again soon (step: 6 cm)
CORNER_SPIN_MIN_LEG_CM = 7.  # ... only if the line after it runs on this far without another sharp bend (not a jog)
CORNER_SPIN_CONFIRM = 1     # frames that must see the same corner before the robot commits to it
CORNER_MEMORY = True       # keep only the short camera blind-zone route, including across a brief mask dropout
CORNER_PIVOT = False       # smooth path following; do not spin in place at every detected sharp bend
SMOOTH_PATH = True         # locally round real corners; preserve each bend in tight S/zigzag paths
SMOOTH_RADIUS_CM = 2.5     # maximum local corner radius; reduced automatically when bends are close together
SMOOTH_SIMPLIFY_CM = 0.35  # remove sub-pixel skeleton jitter before local corner rounding
BLIND_NODE_CM = 3.5          # planner NODE_R_CM: a junction closer than BEV_X_MIN + this is unresolvable from the camera
START_AT_ENTRY_NODE = True   # nearest segment begins at a junction -> the robot is arriving at that junction (stem cut)
ROUTE_JOIN_CM = 2.5        # a new route joins the remembered one if its first point lies this close to it
ROUTE_MEMORY_CM = 20.0     # with nothing in view, follow the remembered route at most this far (odometer)
ROUTE_BEHIND_CM = 3.0      # remembered route kept until this far behind the axle
CORNER_IN_CM = 5.0         # corner test: approach direction over this length ...
CORNER_OUT_CM = 6.0        # ... exit direction over this length (a real exit leg, not a dash wiggle)
CORNER_MIN_DEG = 60.0      # ... turning at least this much
CORNER_STRAIGHT_CM = 1.2   # ... both legs straight within this (junction rounding passes, staggered dashes do not)
CORNER_LAT_CM = 3.0        # the corner must be on the robot's own line (this close sideways)
PIVOT_AT_CM = 1.0          # turn in place when the corner is this close ahead of the axle
PIVOT_EXIT_LOOK_CM = 8.0   # exit-leg direction measured this far along it
PIVOT_MAX_DEG = 150.       # safety: one corner turn never exceeds this (odometry yaw)
PIVOT_DONE_DEG = 8.0       # stop turning when the exit leg is this close to straight ahead
FAST_LOOKAHEAD_CM = 10.0   # normal lookahead; controller_ipm shortens it only when several bends are packed together
PP_LOOKAHEAD_CM = 10.0    # goal point distance from the axle (must exceed BEV_X_MIN_CM)
PP_SLOW_GAIN = 6.0        # speed /= 1 + gain*|curvature|, curvature in 1/cm
GAP_MAX_CM = 12.0         # bridge a gap to the next tape piece up to this far
GAP_MAX_ANGLE_DEG = 40.0  # ... if it lies within this angle of the current path direction

# Green squares (model + colour backup) and junction boxes; junction logic lives in planner.py.
GREEN_HSV_LO = (38, 50, 30)   # colour backup for markers the model misses; S 50: far/blurred squares measured S 66, floor S 23 (layout-2 push 81533)
GREEN_HSV_HI = (95, 255, 255)
GREEN_MIN_AREA_CM2 = 1.5
GREEN_MODEL_CONF = 0.60       # same thresholds as robot_tracking
JUNCTION_MODEL_CONF = 0.40

GREEN_COLOR_BACKUP = True     # add colour-found squares to the model's green boxes (model misses near squares)


# Arrival direction at a junction whose incoming line is hidden below the view (planner.py):
#   'robot'     = the robot's own heading (no memory)
#   'heading'   = the line direction seen in the previous frame (one value kept)
#   'decisions' = decisions made while a junction was fully visible are kept until it is passed
ARRIVAL_MODE = 'robot'

# Holding a planned LEFT/RIGHT until it is done (operator, 2026-12-06: try both, keep the better):
#   'none'     = decide every frame from what is visible (the squares can leave the view before the turn)
#   'remember' = a LEFT/RIGHT/U_TURN decided with squares in view is kept at its floor position until passed
#   'commit'   = with the junction within COMMIT_TURN_CM, drive to it and turn on the spot onto the exit
#   'both'     = remember + commit
TURN_HOLD = 'remember'
COMMIT_TURN_CM = 15.
COMMIT_FRAMES = 3       # commit v2: the same LEFT/RIGHT on this many consecutive frames before committing

CORNER_REACHED_CM = 4.  # crisp corners: aim at a sharp route corner until it is this close to the axle

# Path memory through the camera blind zone (operator 2026-12-07: test vs committed turns)
PATH_HOLD = False          # never replay a cached multi-junction route after the live route disappears
HOLD_GOOD_CM = 15.          # a route counts as "good" if its first LEFT/RIGHT junction is at least this far ahead
HOLD_RELEASE_PAST_CM = 8.   # stop following the held route this far past its last turn junction
HOLD_MAX_TRAVEL_CM = 30.    # safety: never follow a held route longer than this
PIVOT_DEG = 35.         # PATH_HOLD: turn in place on a held route when it points this far off the heading
PIVOT_COMMAND = 0.15    # in-place rotation wheel command (same as the U-turn spin)


# ---------------------------------------------------------------------------------------------- v19 obstacle stop
# obstacle.py: STOP when the camera (priority) OR the sonar (backup) sees an obstacle within OBSTACLE_STOP_CM of the
# sonar, WAIT until both see it gone for OBSTACLE_CLEAR_S, then go on following the line.
OBSTACLE_STOP = True
OBSTACLE_CLASS = 2            # best_combined4 classes: 0 line, 1 green_marker, 2 obstacle, 3 junction
OBSTACLE_CONF = 0.60          # model confidence (v20: 0.50 -> 0.60; false boxes on the line were 0.53-0.88)
OBSTACLE_STOP_CM = 10.0       # stop distance, measured from the sonar (front of the robot)
OBSTACLE_RELEASE_CM = 14.0    # go again only when nothing is closer than this (hysteresis: no creeping at the limit)
OBSTACLE_CLEAR_S = 1.0        # ... continuously for this long (the hand that removes the object is out of the way)
OBSTACLE_SENSOR_X_CM = 5.0    # MEASURE: sonar/front position along the heading in IPM floor coordinates (same origin
                              # as the IPM, ~ the camera mount). Image bottom = ~9 cm in IPM coords on this robot.
OBSTACLE_MAX_RANGE_CM = 60.0  # v22: camera floor distances outside 0..this are invalid (above the horizon): ignored
OBSTACLE_CORRIDOR_CM = 11.0   # camera: only boxes reaching within this to the left/right of the robot's centre line
OBSTACLE_EDGE_PX = 3          # a box this close to the image bottom touches the nearest visible floor
OBSTACLE_CAMERA_CONFIRM = 2   # consecutive frames that must see it close (one false box does not stop the robot)
OBSTACLE_RELEASE_VIEW_CM = 12.0  # sonar silent: also need the line seen running on this far ahead (1 of the last 3 frames)
OBSTACLE_CLEAR_FRAMES = 3     # consecutive frames that must see it gone before the release timer starts

OBSTACLE_CHECK_CONTENT = True # v20: ignore camera boxes that are the red finish tile (obstacle.real_object):
OBSTACLE_MAX_RED_FRAC = 0.30  # ... at least this much strong red inside the box
OBSTACLE_RED_FLAT_RATIO = 1.3 # ... and the box this much wider than tall (lying flat; a red can stands up: kept)
OBSTACLE_SONAR = True         # read the sonar (own process); if it fails to start, the camera alone is used (warning)
SONAR_READER = ''
SONAR_TRIG_PIN = 19
SONAR_ECHO_PIN = 22            # YOUR TESTED CODE: 'file:function', e.g. 'my_sonar:get_distance' for my_sonar.py in this
                              # folder with get_distance() -> cm (None = bad reading). Empty = built-in HC-SR04 reader
                              # on the pins below (Jetson.GPIO, BOARD numbering).
# The assignments below are the effective defaults. Zero leaves the built-in sonar unconfigured.
SONAR_TRIG_PIN = 0            # SET to your wiring if SONAR_READER is empty (0 = not set: sonar off)
SONAR_ECHO_PIN = 0
SONAR_PERIOD_S = 0.06         # one ping every 60 ms (HC-SR04 needs >= 60 ms between pings to avoid old echoes)
SONAR_MIN_CM = 2.0            # readings outside the sensor's range are invalid (HC-SR04: 2 - 400 cm)
SONAR_MAX_CM = 400.0
SONAR_STALE_S = 0.4           # no valid reading for this long: the sonar is ignored until it reads again
