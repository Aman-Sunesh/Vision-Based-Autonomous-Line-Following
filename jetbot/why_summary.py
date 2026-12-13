# -------------------------------------------------------------------------
# What this file does:
# Reads local tracking CSVs, counts diagnostic tags while armed, and
# lists the moments when several tags appeared together.
# -------------------------------------------------------------------------
"""Summary of the CSV 'why' column (v21 diagnosis):   python3 why_summary.py [logs/tracking_....csv]
Without an argument: the newest log. Counts how often each memory / gate acted while armed, and lists the moments
where several acted together (where to look in the video)."""
import collections
import csv
import glob
import os
import sys

EXPLAIN = {
    'no-graph': 'the mask gave no usable line piece (segmentation / lighting)',
    'no-start': 'line pieces in view, but none where the robot is',
    'gate-reject': 'continuity gate threw away the line in view (not on the previous route)',
    'gate-changed': 'continuity gate chose another line piece than the nearest one',
    'walk-empty': 'a start was found but the walk produced no route',
    'bend-cut': 'route shortened at a bend next to unseen floor (v18 rule)',
    'bend-cut-all': 'route removed completely by the bend rule (v18)',
    'rotating-ignored': 'frame ignored for turns: robot rotating (no marked turn in it)',
    'rotating-ignored-turn': 'frame WITH a marked LEFT/RIGHT ignored: robot rotating',
    'done-skip-turn': 'marked turn skipped: within 6 cm of a junction already turned',
    'done-skip-corner': 'corner skipped: within 6 cm of a junction/corner already turned',
    'route-memory': 'nothing usable in view: driving the old (remembered) route',
    'route-memory-used-up': 'remembered route used up (20 cm): fell back to coasting',
    'guard-reject': 'after a turn: new route thrown away (not on the exit plan)',
    'committed-kept': 'corner in the blind zone: the route that saw it was kept',
}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', '*.csv')), key=os.path.getmtime)
    rows = list(csv.DictReader(open(path)))
    if not rows or 'why' not in rows[0]:
        print(path, ': no "why" column (log from before v21)'); return
    armed = [r for r in rows if not r['mode'].startswith(('DISARMED', 'PREVIEW', 'STALE', 'LOADING'))]
    t0 = float(rows[0]['capture_s'])
    c = collections.Counter(t for r in armed for t in r['why'].split(';') if t)
    print('%s: %d armed frames\n' % (os.path.basename(path), len(armed)))
    print('%-24s %6s %6s  %s' % ('tag', 'frames', '%', 'meaning'))
    for tag, n in c.most_common():
        print('%-24s %6d %5.1f%%  %s' % (tag, n, 100. * n / max(1, len(armed)), EXPLAIN.get(tag, '')))
    print('\nmoments where 2+ tags acted together (time from log start):')
    for r in armed:
        tags = [t for t in r['why'].split(';') if t]
        if len(tags) >= 2:
            print('  %7.2f s  %-8s %-28s %s' % (float(r['capture_s']) - t0, r['mode'], r['junction'][:28], ', '.join(tags)))


if __name__ == '__main__':
    main()
