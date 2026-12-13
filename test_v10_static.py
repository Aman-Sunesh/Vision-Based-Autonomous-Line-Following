# -------------------------------------------------------------------------
# What this file does:
# Reads planner, controller, and config source text and checks for
# specific implementation patterns from the original regression.
# -------------------------------------------------------------------------
"""Source-level safety checks that run even when OpenCV is unavailable."""
import pathlib


ROOT = pathlib.Path(__file__).resolve().parent


def main():
    cfg = (ROOT / 'config.py').read_text()
    planner = (ROOT / 'planner.py').read_text()
    planner2 = (ROOT / 'planner2.py').read_text()
    controller = (ROOT / 'controller_ipm.py').read_text()

    assert 'HOLD_MAX_TRAVEL_CM = 30.' in cfg
    assert "self.no_rule = False" in planner
    assert "if getattr(self, 'no_rule', False):" in planner
    assert "self.held = None" in planner
    assert 'STRAIGHT_RECOVER_DEG = 40.' in planner2
    assert 'self.no_rule = True' in planner2
    assert 'near_enough = node[0] <= C.BEV_X_MIN_CM + 12.' in planner2
    assert 'def adaptive_lookahead' in controller
    assert 'look=adaptive_lookahead(ahead, C.FAST_LOOKAHEAD_CM)' in controller

    print('PASS v10 stale-hold and dense-bend safeguards are present')


if __name__ == '__main__':
    main()
