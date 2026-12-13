# -------------------------------------------------------------------------
# What this file does:
# Times planner and controller stages in an offline track simulation
# and prints per-stage timing summaries.
# -------------------------------------------------------------------------
"""Where does the vision path step spend its time?  python3 time_path_parts.py [sim seconds, default 30]
Runs the real pipeline on simulated camera frames of the track (no camera, no motors needed) with a timer
around each part. Run it on the Jetson: the split there is what matters. Takes a few minutes on the Nano."""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, importlib
import rt_ipm, planner, holefill, controller_ipm, markers, line_following_ipm
T = {}
def wrap(mod, name, label):
    f = getattr(mod, name)
    def g(*a, **k):
        t = time.perf_counter(); out = f(*a, **k); T[label] = T.get(label, 0.) + time.perf_counter() - t; return out
    setattr(mod, name, g)
wrap(rt_ipm.RTPipeline, 'step', 'TOTAL path step')
wrap(holefill, 'fill', 'hole filling (total)'); wrap(holefill, 'thin_dark', '  of which black-hat (thin_dark)')
wrap(planner, 'build_graph', 'graph building (total)'); wrap(planner, '_trace', '  of which _trace')
wrap(planner, 'tape_only', '  of which tape_only'); wrap(planner, 'skeletonize', '  of which skeletonize')
for nm in ('follow',): wrap(rt_ipm, nm, 'steering in vision (follow)') if hasattr(rt_ipm, nm) else None
wrap(markers, 'green_color_bev', 'green colour backup'); rt_ipm.green_color_bev = markers.green_color_bev
wrap(rt_ipm.RTPipeline, '_memory', 'floor memory'); wrap(rt_ipm.RTPipeline, '_cut_unknown_bend', 'blind-edge bend check')
import sim_track as st, sim_ipm
from ipm import IPM
track = st.Track(); ipm = IPM(); cam = sim_ipm.Camera(ipm)
n = [0]; o = rt_ipm.RTPipeline.step
def cnt(self, *a): n[0] += 1; return o(self, *a)
rt_ipm.RTPipeline.step = cnt
st.run(track, ipm, cam, st.PLANTS['real'], track.cfg['start'], T=float(sys.argv[1]) if len(sys.argv) > 1 else 30., seed=1)
tot = T['TOTAL path step']
for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
    print('%-36s %6.2f ms/frame  %5.1f %%' % (k, 1000 * v / n[0], 100 * v / tot))
print('frames', n[0])
