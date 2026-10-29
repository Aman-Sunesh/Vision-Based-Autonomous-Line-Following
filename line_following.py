import cv2
import numpy as np
import math
import heapq

import cv2, numpy as np, time, math, threading, heapq


# --- Settings. These work without any metric calibration. ---
CAM_W, CAM_H = 640, 480      # Original camera resolution
PROC_W, PROC_H = 320, 240    # Reduce camera resolution
BASE_MOTOR = 0.11            # JetBot normalized forward command (not m/s)
SLOW_MOTOR = 0.09           # gentle slowing near sharp turns
MAX_MOTOR = 0.27             # calibrated upper forward range
MIN_MOVING_MOTOR = 0.105     # calibrated lower forward range ~0.10
TURN_GAIN = 0.15             # pixel-error steering response
LOOKAHEAD_PX = 35            # distance along segmented centerline in 320x240 image
LOST_COAST_SEC = 0.30        # short dropout; no arbitrary feature-count tests
FPS_LIMIT = 9.0
DISPLAY_FPS = 3.0


OPEN_KERNEL = np.ones((3,3), np.uint8)
CLOSE_KERNEL = np.ones((5,5), np.uint8)


def black_mask(frame):
    """Method-2-style dark-line segmentation, at half camera resolution."""
    img = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(blur, min(float(t), 105.0), 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_KERNEL)
    mask[:, :int(.06*PROC_W)] = 0
    mask[:, int(.94*PROC_W):] = 0
    return img, mask


def choose_track(mask, previous_x=None):
    """Choose an actual black component, not a number of keypoints/features."""
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    for i in range(1, count):
        x,y,w,h,area = stats[i]
        if area < 35:   # reject tiny specks of floor texture, not a feature-count gate
            continue
        # Prefer black component that comes closest to the robot (bottom of image).
        anchor_x = previous_x if previous_x is not None else PROC_W/2.0
        # Use centroid as tie-break only; a long vertical tape can have a distant centroid.
        bottom = y + h
        score = 2.2*(PROC_H-bottom) + .22*abs(centres[i,0]-anchor_x) - .003*area
        candidates.append((score, i, bottom))
    if not candidates:
        return np.zeros_like(mask), False
    candidates.sort()
    best = candidates[0]
    # A component fully at the top, not approaching the near camera, is not yet followable.
    if best[2] < .53*PROC_H:
        return np.zeros_like(mask), False
    return np.uint8(labels == best[1])*255, True


def row_centerline(mask, previous_x=None):
    """Track midpoint of black runs from near to far, no required number of rows."""
    route=[]
    last_x=float(previous_x) if previous_x is not None else PROC_W/2.0
    blanks=0
    for y in range(int(.94*PROC_H), int(.20*PROC_H), -7):
        band = mask[max(0,y-3):min(PROC_H,y+4)]
        support = (band > 0).sum(axis=0)
        valid = np.flatnonzero(support >= 2)
        if not len(valid):
            if route:
                blanks += 1
                if blanks > 3: break
            continue
        runs = np.split(valid, np.where(np.diff(valid)>1)[0]+1)
        options=[]
        for run in runs:
            if len(run)<2: continue
            x = float(np.average(run,weights=support[run]))
            options.append((abs(x-last_x), x))
        if not options:
            continue
        _, x = min(options)
        if route and abs(x-last_x)>85:
            continue
        route.append((x,float(y)))
        last_x=x
        blanks=0
    return np.asarray(route,dtype=float).reshape(-1,2)


def skeleton_line(mask):
    """Morphological thinning on 320x240; optional help for sideways line segments."""
    cross=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    todo=mask.copy()
    skeleton=np.zeros_like(mask)
    for i in range(36):
        if cv2.countNonZero(todo)==0: break
        opened=cv2.morphologyEx(todo,cv2.MORPH_OPEN,cross)
        skeleton=cv2.bitwise_or(skeleton,cv2.subtract(todo,opened))
        todo=cv2.erode(todo,cross)
    return skeleton


def trace_skeleton(mask, previous_x=None):
    sk=skeleton_line(mask)
    yy,xx=np.where(sk > 0)
    if len(xx)==0: return np.empty((0,2),float)
    pts=np.column_stack((xx,yy))
    # Find a start point nearest to the robot; Dijkstra finds a path around 90-degree corners.
    ref_x = PROC_W/2 if previous_x is None else previous_x
    seed=int(np.argmin(1.8*(PROC_H-yy)+.6*np.abs(xx-ref_x)))
    index={(int(x),int(y)):i for i,(x,y) in enumerate(pts)}
    dist=np.full(len(pts),float('inf'))
    pred=np.full(len(pts),-1,np.int32)
    dist[seed]=0.
    heap=[(0.,seed)]
    while heap:
        du,u=heapq.heappop(heap)
        if du>dist[u]+1e-8: continue
        ux,uy=pts[u]
        for dx,dy in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            j=index.get((int(ux+dx),int(uy+dy)))
            if j is None: continue
            nd=du+(1.4142 if dx and dy else 1.)
            if nd<dist[j]:
                dist[j]=nd;pred[j]=u;heapq.heappush(heap,(nd,j))
    reachable=np.flatnonzero(np.isfinite(dist))
    if not len(reachable):return np.empty((0,2),float)
    end=int(reachable[np.argmax(dist[reachable])])
    route=[]
    while end>=0:
        route.append(pts[end]);end=int(pred[end])
    return np.asarray(route[::-1],float).reshape(-1,2)


def path_length(path):
    if len(path)<2:return 0.
    return float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())


def observe(frame, previous_x=None):
    view, raw=black_mask(frame)
    mask, has_line=choose_track(raw,previous_x)
    if not has_line:
        return dict(view=view,mask=mask,route=np.empty((0,2)),target=None,
                    near=None,method='NO LINE',has_line=False)
    bands=row_centerline(mask,previous_x)
    skel=trace_skeleton(mask,previous_x)
    # Prefer extended skeleton when it covers near-to-far tape; otherwise use robust band centers.
    # Unlike old notebook, we assess path coverage, not the number of skeleton points.
    use_skeleton=(path_length(skel)>50 and
                  (len(bands)<2 or
                   (skel[:,1].max()>=bands[:,1].max()-20 and
                    skel[:,1].min()<=bands[:,1].min()+25 and
                    path_length(skel)>=.65*path_length(bands))))
    route=skel if use_skeleton else bands
    method='SKELETON' if use_skeleton else 'BANDS'

    # Bridge short, separated tape dashes in the forward direction.
    # Ignore wide horizontal features such as tile seams.
    if len(route) >= 2:
        count, labels, stats, centres = cv2.connectedComponentsWithStats(raw, 8)
        current = route[-1].copy()
        extensions = []

        for _ in range(3):
            candidates = []
            for i in range(1, count):
                x, y, w, h, area = stats[i]
                cx, cy = centres[i]
                bottom = y + h

                if area < 35 or h < 12 or w > 0.8*h:
                    continue
                if not (12 < current[1] - bottom < 115):
                    continue
                if abs(cx - current[0]) > 90:
                    continue

                score = (current[1] - bottom) + 0.5*abs(cx - current[0])
                candidates.append((score, i, cx, cy))

            if not candidates:
                break

            _, i, cx, cy = min(candidates)
            extensions.append((cx, cy))
            current = np.array([cx, cy])

        if len(extensions) >= 2:
            route = np.vstack((route, np.asarray(extensions)))
            method = 'DASH BRIDGE'

    if len(route)==0:
        return dict(view=view,mask=mask,route=route,target=None,near=None,
                    method='NO CENTER',has_line=False)
    # Aim at a point ahead ALONG the visible path, rather than guessing world coordinates.
    if len(route)>1:
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
        idx=int(min(len(route)-1,np.searchsorted(s,LOOKAHEAD_PX)))
    else: idx=0
    return dict(view=view,mask=mask,route=route,target=route[idx],
                near=route[0],method=method,has_line=True)


def clamp_wheel(u):
    if u<.05:return 0.
    return float(np.clip(u,MIN_MOVING_MOTOR,MAX_MOTOR))


def control(obs,last_steer):
    near,target=obs['near'],obs['target']
    nx,ny=near;tx,ty=target
    # Camera image x increases right. Positive steer means turn LEFT.
    e_near=(PROC_W/2.0-nx)/(PROC_W/2.0)
    e_target=(PROC_W/2.0-tx)/(PROC_W/2.0)
    heading=(nx-tx)/(PROC_W/2.0)
    steer_raw=(.32*e_near + .58*e_target + .22*heading)*TURN_GAIN
    steer_raw=float(np.clip(steer_raw,-.145,.145))
    corner_angle=abs(math.degrees(math.atan2(tx-nx,max(1.,ny-ty))))
    # Smooth slight updates but react faster when a sharp turn comes into view.
    response=.65 if corner_angle>30 else .34
    steer=(1.-response)*last_steer+response*steer_raw
    # Tight 90-degree tape: take the corner rather than driving too far forward.
    if corner_angle > 75 and abs(tx-nx) > 22:
        steer=math.copysign(max(abs(steer),.09),nx-tx)
    base=SLOW_MOTOR if corner_angle>28 else BASE_MOTOR
    left=clamp_wheel(base-steer)
    right=clamp_wheel(base+steer)
    # One-wheel-hold turn for sharp corners when visually indicated.
    if corner_angle > 80 and abs(steer) > .065:
        if steer>0:
            left,right=0.,max(.17,right)
        else:
            left,right=max(.17,left),0.
    return left,right,steer,corner_angle


def debug_image(obs,left=0.,right=0.,mode='PREVIEW'):
    img=obs['view'].copy()
    path=obs['route']
    cv2.line(img,(PROC_W//2,0),(PROC_W//2,PROC_H-1),(255,255,0),1)
    if len(path)>1:
        cv2.polylines(img,[np.rint(path).astype(np.int32).reshape(-1,1,2)],False,(0,255,0),2)
    if obs['near'] is not None:
        cv2.circle(img,tuple(np.rint(obs['near']).astype(int)),5,(255,255,0),-1)
    if obs['target'] is not None:
        cv2.circle(img,tuple(np.rint(obs['target']).astype(int)),7,(0,255,255),2)
    cv2.rectangle(img,(0,0),(PROC_W-1,34),(0,0,0),-1)
    cv2.putText(img,'%s: %s'%(mode,obs['method']),(5,13),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
    cv2.putText(img,'left=%.3f  right=%.3f'%(left,right),(5,29),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
    return cv2.resize(img,(CAM_W,CAM_H),interpolation=cv2.INTER_LINEAR)
