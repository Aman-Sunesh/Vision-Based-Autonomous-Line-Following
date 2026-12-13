# -------------------------------------------------------------------------
# What this file does:
# Defines the wheel-request object exchanged by the vision and motor loops.
# It carries left and right requests and a mode, with optional runtime fields.
# -------------------------------------------------------------------------
class Command(object):
    def __init__(self, left=0., right=0., mode='STOP'):
        self.left, self.right, self.mode = left, right, mode
