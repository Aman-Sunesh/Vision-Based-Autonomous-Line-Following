# -------------------------------------------------------------------------
# What this file does:
# Provides a placeholder distance function for a team-supplied sonar
# reader. The obstacle worker can load that function through configuration.
# -------------------------------------------------------------------------
"""PUT YOUR TEAM'S TESTED SONAR CODE HERE, then in config.py set:   SONAR_READER = 'my_sonar:get_distance'

The runtime calls (in its own process, so a slow echo never delays the motors):
    setup()          once at start (GPIO mode, pins, serial port, ...)       - optional
    get_distance()   every SONAR_PERIOD_S: distance in cm (float). Return None for a bad reading,
                     float('inf') when nothing is in range.                  - required
    cleanup()        once at exit (GPIO.cleanup(), close the port, ...)       - optional

Keep your code exactly as it worked; only wrap it in these functions. Example shape for an HC-SR04 on the
Jetson header (replace the pin numbers and the body with yours):

    import time
    import Jetson.GPIO as GPIO
    TRIG, ECHO = 7, 11                       # BOARD numbering: YOUR pins

    def setup():
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(TRIG, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(ECHO, GPIO.IN)

    def get_distance():
        GPIO.output(TRIG, True); time.sleep(0.00001); GPIO.output(TRIG, False)
        t_end = time.time() + 0.02
        while GPIO.input(ECHO) == 0:
            if time.time() > t_end: return None
        start = time.time()
        while GPIO.input(ECHO) == 1:
            if time.time() - start > 0.03: return float('inf')
        return (time.time() - start) * 34300 / 2

    def cleanup():
        GPIO.cleanup()

Check it on the robot with:   python3 test_sonar.py
"""


def get_distance():
    raise NotImplementedError('paste your sonar code into my_sonar.py (see the comment at the top)')
