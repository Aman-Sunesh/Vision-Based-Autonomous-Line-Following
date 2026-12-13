# -------------------------------------------------------------------------
# What this file does:
# Starts the vision worker and runs the JetBot motor loop. Exchanges wheel
# requests and pose, checks stop conditions, and writes local status and logs.
# -------------------------------------------------------------------------
"""IPM build of robot_tracking: newest camera frame -> line inference -> bird's-eye (IPM) mask -> robot_tracking's
DashTracker / GreenPlanner / CornerGuide / StraightGapRecovery on that mask (rt_ipm.py) -> pure pursuit in cm.
Main process (motors, watchdog, legacy junction turns, red stop) is robot_tracking's unchanged.
Two processes: newest camera frame -> line inference -> path -> requested wheels;
main process owns motors and independently checks freshness and manual stop.
"""
import os
import controller_ipm as _ctl                   # v21: DIAG tags for the CSV 'why' column
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','GOTO_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import argparse
import csv
import multiprocessing as mp
import signal
import time
import traceback
import cv2
import numpy as np
import config as C
from messages import Command
from red_detection import find_red_line
from legacy_turn import LegacyTurn


def line_ahead(line_mask):
    """Does a line cross the bottom of the image near the middle? (any line, not only the tracked one)
    Ends a spin: True when the robot faces a line."""
    H, W = line_mask.shape
    band = line_mask[int(C.LINE_AHEAD_BAND[0] * H):int(C.LINE_AHEAD_BAND[1] * H)]
    columns = np.flatnonzero(band.mean(axis=0) > C.LINE_AHEAD_MIN_FILL)
    if len(columns) == 0:
        return False
    runs = np.split(columns, np.where(np.diff(columns) > 1)[0] + 1)
    return any(abs(r.mean() - W / 2.0) < C.LINE_AHEAD_HALF_WIDTH * W for r in runs if len(r) >= 3)



def bridge_gap(cmd, ahead, gate, fresh, new, lost_odo, odometer):
    """Coast straight through a tape gap for a fixed DISTANCE (odometer) after the last FOLLOW frame:
    GAP_COAST_CM, or GAP_COAST_AHEAD_CM when a line is seen ahead. lost_odo = odometer at the last FOLLOW."""
    if not gate or not fresh:
        return cmd, None
    if cmd.mode in ('FOLLOW','DASH_STRAIGHT'):
        return cmd, odometer
    # Do not initiate blind motion before a valid FOLLOW after arming/staleness.
    if cmd.mode == 'STOP' and lost_odo is not None:
        limit = C.GAP_COAST_AHEAD_CM if ahead else C.GAP_COAST_CM
        if odometer - lost_odo <= limit:
            return Command(C.BASE_MOTOR, C.BASE_MOTOR, 'COAST'), lost_odo
    return cmd, lost_odo


def turn_label(cmd):
    """v12: 'TURN LEFT approach' / 'TURN RIGHT arc' while the motor-side turn manoeuvre owns the wheels, else ''."""
    j = str(getattr(cmd, 'junction', '') or '')
    return j if j.startswith('TURN') else ''


def gate_ok(path, heartbeat, now=None):
    """Motion permitted: the gate file exists and, with a heartbeat, was refreshed within `heartbeat` seconds
    (a remote supervisor that loses its link stops refreshing it, so the robot stops by itself)."""
    try:
        age=(time.time() if now is None else now)-os.path.getmtime(path)
    except OSError:
        return False
    return heartbeat<=0 or age<=heartbeat


# Avoid competing motor owners by holding an advisory lock for the lifetime of this runtime.
def single_instance_lock():
    """Refuse to start while another runtime holds the lock (two runtimes would fight over motors and files)."""
    import fcntl
    f=open(os.path.join(C.HERE,'runtime.lock'),'w')
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('Another runtime.py is already running here; stop it first.')
    f.write(str(os.getpid())); f.flush()
    # builds live in sibling folders (robot_tracking_ipm, robot_tracking_ipm_v2, ...): each has its own lock file,
    # so also refuse while a runtime of ANY sibling build holds its lock (only one process may own the motors)
    import glob
    for p in glob.glob(os.path.join(os.path.dirname(C.HERE),'*','runtime.lock')):
        if os.path.realpath(p)==os.path.realpath(f.name):
            continue
        g=open(p,'a')
        try:
            fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(g,fcntl.LOCK_UN)
        except OSError:
            raise SystemExit('A runtime.py of another build is running (%s); stop it first.'%os.path.dirname(p))
        finally:
            g.close()
    return f


def red_latch(latched, gate, red_seen, fresh, red_visible, reset_requested):
    """Original RED_STOP stays latched until explicit RESET off the red."""
    if gate and red_seen:
        latched = True
    if latched and reset_requested and fresh and not red_visible and not red_seen:
        return False, True
    return latched, False


# The worker sends observations and proposed commands over a pipe. The motor loop decides actuation.
def vision(send, stop, source, backend, preview, motion):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)
    cam=None
    try:
        from camera import Camera
        from perception import load_model
        from ipm import IPM
        from rt_ipm import RTPipeline
        from obstacle import camera_obstacle
        model=load_model(backend)
        ipm=IPM(); print('IPM homography:',ipm.source,flush=True)
        cam=Camera(source=source, fps=15 if source else None)
        pipe=RTPipeline(ipm)
        n=0; last_preview=0.; started=time.monotonic()
        while not stop.is_set():
            item=cam.newest(after=n,timeout=.1)
            if item is None:
                if n==0 and time.monotonic()-started>C.CAMERA_START_TIMEOUT_S:
                    raise RuntimeError('Camera start timeout')
                continue
            frame,t,n=item
            mask,conf=model(frame)
            p=time.perf_counter()
            with motion.get_lock():
                state=tuple(motion[:])
            cmd,route,aim,bev,route_px=pipe.step(frame,mask,model.green_boxes,model.junction_boxes,state,t)
            obs=camera_obstacle(getattr(model,'obstacle_boxes',[]),ipm,frame.shape[:2],frame,mask) if getattr(C,'OBSTACLE_STOP',False) else None
            cmd.obstacle=(obs[0],obs[1]) if obs is not None else None      # (floor x cm at capture, confidence)
            q=time.perf_counter()
            end=q
            ahead = line_ahead(mask) if cmd.mode == 'STOP' else False
            red_box=find_red_line(frame)
            send.send(('frame',n,t,cmd,conf,len(route),model.ms,(q-p)*1000,(end-q)*1000,ahead,red_box is not None))
            # Preview is optional, throttled, and never passed through the motor IPC.
            snap=os.path.join(os.path.dirname(preview),'snap') if preview else None
            if snap and os.path.isfile(snap):      # one-shot raw capture for offline replay (replay_rt.py format)
                d=os.path.join(os.path.dirname(preview),'snap_%d'%n); os.makedirs(d,exist_ok=True)
                cv2.imwrite(os.path.join(d,'frame.jpg'),frame); cv2.imwrite(os.path.join(d,'mask.png'),mask.astype(np.uint8)*255)
                import json
                with open(os.path.join(d,'detections.json'),'w') as fh:
                    json.dump(dict(green=[dict(box=[float(v) for v in b[:4]],score=float(b[4])) for b in model.green_boxes],
                                   junction=[dict(box=[float(v) for v in b[:4]],score=float(b[4])) for b in model.junction_boxes],
                                   obstacle=[dict(box=[float(v) for v in b[:4]],score=float(b[4])) for b in getattr(model,'obstacle_boxes',[])],
                                   label=pipe.label),fh)
                os.unlink(snap)
            rec=os.path.join(os.path.dirname(preview),'record') if preview else None
            recording=rec is not None and os.path.isdir(rec)
            if preview and time.monotonic()-last_preview>=1./(C.RECORD_FPS if recording else C.DISPLAY_FPS):
                draw_preview(preview,frame,mask,bev,route,aim,pipe,cmd,(q-p)*1000,red_box,ipm,getattr(model,'obstacle_boxes',[]))
                if recording:                     # keep every preview + the raw inputs while remote/record exists
                    import shutil, json
                    shutil.copyfile(preview,os.path.join(rec,'f%06d.jpg'%n))
                    cv2.imwrite(os.path.join(rec,'raw%06d.jpg'%n),frame,[cv2.IMWRITE_JPEG_QUALITY,90])
                    cv2.imwrite(os.path.join(rec,'mask%06d.png'%n),mask.astype(np.uint8)*255)
                    with open(os.path.join(rec,'det%06d.json'%n),'w') as fh:
                        json.dump(dict(t=t,motion=list(state),label=pipe.label,mode=cmd.mode,
                                       green=[[float(v) for v in b] for b in model.green_boxes],
                                       junction=[[float(v) for v in b] for b in model.junction_boxes],
                                       obstacle=[[float(v) for v in b] for b in getattr(model,'obstacle_boxes',[])],
                                       route=[[float(v) for v in p] for p in route]),fh)
                last_preview=time.monotonic()
    except Exception:
        try: send.send(('error',traceback.format_exc()))
        except (OSError,EOFError): pass
    finally:
        if cam is not None: cam.close()
        send.close()


def draw_preview(path,frame,mask,bev,route,aim,pipe,cmd,path_ms,red_box,ipm,obstacles=()):
    out=frame.copy()
    from obstacle import real_object
    for b in obstacles:                    # v19: obstacle boxes (red = close, orange = counted, grey = rejected + why)
        x0,y0,x1,y1,sc=[float(v) for v in b[:5]]
        ok,why=real_object(frame,mask,(x0,y0,x1,y1)) if getattr(C,'OBSTACLE_CHECK_CONTENT',True) else (True,'')
        if sc<C.OBSTACLE_CONF: ok,why=False,'low conf'
        close=ok and getattr(cmd,'obstacle',None) is not None and cmd.obstacle[0]-C.OBSTACLE_SENSOR_X_CM<=C.OBSTACLE_RELEASE_CM
        col=(0,0,255) if close else ((0,200,255) if ok else (160,160,160))
        cv2.rectangle(out,(int(x0),int(y0)),(int(x1),int(y1)),col,2)
        cv2.putText(out,'obstacle %.2f%s'%(sc,'' if ok else ' (ignored: '+why+')'),(int(x0),max(14,int(y0)-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,col,1,cv2.LINE_AA)
    out[mask]=(out[mask].astype(np.float32)*.6+np.array([255,160,0])*.4).astype(np.uint8)
    if len(route)>1:
        p=ipm.ground_to_image(route); p=p[np.isfinite(p).all(1)]
        cv2.polylines(out,[np.rint(p).astype(np.int32)],False,(255,255,0),2)
    a=ipm.ground_to_image([aim])[0] if aim is not None else None
    if a is not None and np.isfinite(a).all():
        cv2.circle(out,tuple(int(v) for v in np.rint(a)),6,(0,165,255),-1)
    # Bird's-eye inset (what robot_tracking's modules see), top-right, half size.
    inset=np.zeros((bev.shape[0],bev.shape[1],3),np.uint8); inset[bev]=(255,160,0)
    if len(route)>1:
        cv2.polylines(inset,[np.rint(ipm.ground_to_bev(route)).astype(np.int32)],False,(255,255,0),2)
    for m in pipe.markers:
        c=ipm.ground_to_bev([m])[0]; cv2.circle(inset,(int(c[0]),int(c[1])),5,(0,255,0),2)
    for n in pipe.planner.nodes:
        c=ipm.ground_to_bev([n])[0]; cv2.drawMarker(inset,(int(c[0]),int(c[1])),(255,0,255),cv2.MARKER_TILTED_CROSS,12,2)
    if aim is not None:
        cv2.circle(inset,tuple(np.rint(ipm.ground_to_bev([aim])[0]).astype(int)),5,(0,165,255),-1)
    inset=cv2.resize(inset,(bev.shape[1]*3//4,bev.shape[0]*3//4),interpolation=cv2.INTER_AREA)
    ih,iw=inset.shape[:2]; out[0:ih,out.shape[1]-iw:]=inset
    cv2.rectangle(out,(out.shape[1]-iw,0),(out.shape[1]-1,ih),(255,255,255),1)
    cv2.putText(out,'%s %.3f %.3f | path %.1f ms'%(cmd.mode,cmd.left,cmd.right,path_ms),(8,22),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(out,'IPM '+ipm.source,(8,42),cv2.FONT_HERSHEY_SIMPLEX,.47,(0,255,255),1,cv2.LINE_AA)
    if pipe.label:
        cv2.putText(out,pipe.label,(8,62),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1,cv2.LINE_AA)
    if red_box is not None:
        x1,y1,x2,y2=red_box
        cv2.rectangle(out,(x1,y1),(x2,y2),(0,0,255),2)
        cv2.putText(out,'red stop',(x1,max(16,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),2)
    tmp=path+'.tmp.jpg'
    if cv2.imwrite(tmp,out,[cv2.IMWRITE_JPEG_QUALITY,80]): os.replace(tmp,path)


def atomic_text(path, value):
    if path:
        with open(path+'.tmp','w') as f: f.write(value)
        os.replace(path+'.tmp',path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',default=None,help='Video or image folder; motors prohibited')
    ap.add_argument('--backend',choices=['tensorrt','onnx'],default='tensorrt')
    ap.add_argument('--motors',action='store_true',help='Enable hardware; manual gate required')
    ap.add_argument('--gate',help='Motion permitted only while this file exists')
    ap.add_argument('--parent-pid',type=int,default=None,help='Stop when launching notebook exits')
    ap.add_argument('--preview',default=None,help='Optional latest JPEG path')
    ap.add_argument('--status',default=None,help='Optional latest status text path')
    ap.add_argument('--log',default=None)
    ap.add_argument('--gate-heartbeat',type=float,default=0.,help='Dead-man: the gate counts only if refreshed (mtime) within this many seconds; 0 = off')
    a=ap.parse_args()
    lock=single_instance_lock()
    # Require a live source and a fresh motion gate when hardware mode is requested.
    if a.motors and (a.source or not a.gate): ap.error('--motors requires live camera and --gate')
    if a.gate and os.path.exists(a.gate): ap.error('Remove stale gate before starting')
    cv2.setNumThreads(1)
    from hardware import Motors
    motors=Motors(None); worker=None; recv=None; send=None; stop=None; sonar_proc=None
    log_path=a.log or os.path.join(C.HERE,'logs','tracking_'+time.strftime('%Y%m%d_%H%M%S',time.gmtime())+'.csv')
    os.makedirs(os.path.dirname(os.path.abspath(log_path)),exist_ok=True)
    log=open(log_path,'w',buffering=1); writer=csv.writer(log)
    writer.writerow(['frame','capture_s','mode','requested_left','requested_right','sent_left','sent_right','line_conf','route_points','pre_ms','infer_ms','post_ms','path_ms','controller_ms','capture_to_command_ms','skipped_camera_frames','junction','yaw_deg','odometer_cm','obstacle_camera_cm','obstacle_sonar_cm','obstacle_state','why'])
    print('Log:',log_path,flush=True)
    def terminate(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:
        if a.motors:
            from jetbot import Robot
            motors=Motors(Robot())
        motors.stop()
        # Give vision and optional sonar their own processes, leaving the parent as the motor owner.
        ctx=mp.get_context('spawn'); recv,send=ctx.Pipe(duplex=False); stop=ctx.Event()
        motion=ctx.Array('d',[0.,0.,0.,0.,0.]); previous_gate=False
        fallback=None; resume_epoch=None
        from controller_ipm import FastFollower
        fast=FastFollower() if getattr(C,'FAST_CONTROL',False) else None
        worker=ctx.Process(target=vision,args=(send,stop,a.source,a.backend,a.preview,motion),daemon=True)
        worker.start(); send.close(); send=None
        # v19 obstacle stop: camera (in the vision frames) + sonar (own process), decided here next to the motors
        from obstacle import ObstacleGuard, sonar_worker
        guard=ObstacleGuard() if getattr(C,'OBSTACLE_STOP',False) else None
        sonar=ctx.Array('d',[float('nan'),0.,0.,0.]); sonar_proc=None; pause_t=None
        if guard is not None and getattr(C,'OBSTACLE_SONAR',False) and a.source is None:
            sonar_proc=ctx.Process(target=sonar_worker,args=(sonar,stop),daemon=True); sonar_proc.start()
        atomic_text(a.status,'Loading model; motors stopped')
        started=time.monotonic(); latest=None; last_seq=0; last_status=0.; last_mode=None; lost_frames=None
        red_stopped=False
        reset_path=a.gate+'.reset' if a.gate else None
        while True:
            if a.parent_pid is not None and os.getppid()!=a.parent_pid: break
            new=False; red_seen=False
            if recv.poll(C.CONTROL_PERIOD_S):
                # Drain a backlog; never actuate an older queued result.
                while True:
                    msg=recv.recv()
                    if msg[0]=='error': raise RuntimeError(msg[1])
                    red_seen = red_seen or msg[-1]
                    latest=msg; new=True
                    if not recv.poll(): break
            now=time.monotonic()
            if not worker.is_alive(): raise RuntimeError('Vision process exited')
            if latest is None and now-started>C.WORKER_START_TIMEOUT_S: raise RuntimeError('Vision startup timeout')
            # Check capture age when deciding whether the latest wheel request is safe to apply.
            fresh=latest is not None and 0<=now-latest[2]<=C.PATH_STALE_S
            gate=a.motors and gate_ok(a.gate,a.gate_heartbeat)
            if fresh:
                _,seq,t,cmd,conf,npoints,ms,path_ms,ctl_ms,ahead,red_visible=latest
            else:
                cmd=Command(mode='STALE' if latest else 'LOADING'); ahead=False; red_visible=False
            if guard is not None:                 # v19 obstacle: every motor period, whatever the mode
                if fresh:
                    ob=getattr(latest[3],'obstacle',None)
                    # floor x at capture -> distance from the sonar NOW (minus what was driven since the capture)
                    d=None if ob is None else ob[0]-C.OBSTACLE_SENSOR_X_CM-(motors.odometer_cm-motors.odometer_at(latest[2]))
                    rt=getattr(latest[3],'route',None)
                    view=C.OBSTACLE_RELEASE_VIEW_CM<=0 or (rt is not None and len(rt)>1 and float(np.hypot(*np.diff(np.asarray(rt,float),axis=0).T).sum())>=C.OBSTACLE_RELEASE_VIEW_CM)
                    guard.camera(latest[1],d,view)
                with sonar.get_lock(): sd,st_=sonar[0],sonar[1]
                guard.sonar_reading(sd,st_ if st_>0 else None)
                guard.update(now)
            reset_requested=bool(reset_path and os.path.isfile(reset_path))
            if reset_requested:
                os.unlink(reset_path)
            was_red_stopped=red_stopped
            red_stopped,reset_done=red_latch(red_stopped,gate,red_seen or red_visible,fresh,red_visible,reset_requested)
            if red_stopped or reset_done:
                # Neither START nor coasting may override a red stop; RESET only disarms.
                if a.gate and os.path.isfile(a.gate):
                    try: os.unlink(a.gate)
                    except FileNotFoundError: pass
                gate=False
                lost_frames=None
            if red_stopped:
                cmd=Command(mode='RED_STOP')
                if not was_red_stopped: print('RED_STOP: move off red, press RESET then START',flush=True)
            else:
                if fallback is not None and (not gate or not fresh):
                    # No continuation of a blind maneuver after stale frames or STOP.
                    fallback=None; lost_frames=None
                    if gate and a.gate and os.path.isfile(a.gate):
                        os.unlink(a.gate); gate=False
                if resume_epoch is not None and fresh:
                    if getattr(cmd,'epoch',-1)!=resume_epoch:
                        cmd=Command(mode='FALLBACK_COMPLETE')
                    else:
                        resume_epoch=None
                if gate and fresh and fallback is None:
                    # Accept an armed fallback only in the current arm epoch so it cannot survive a stop or reset.
                    req=getattr(cmd,'fallback',None) if cmd.mode=='JUNCTION_FALLBACK' else None
                    with motion.get_lock(): current_epoch=motion[2]
                    if req is not None and (req[0]=='U_TURN' or (C.TURN_HOLD in ('commit','both') and req[0] in ('LEFT','RIGHT'))) and getattr(cmd,'armed',False) and getattr(cmd,'epoch',-1)==current_epoch:
                        fallback=LegacyTurn(req,motors,now)
                        lost_frames=None
                        print('Legacy junction fallback: '+req[0],flush=True)
                if fallback is not None and gate and fresh:
                    cmd,done,failed=fallback.step(motors,now)
                    if done or failed:
                        fallback=None; lost_frames=None
                        cmd=Command(mode='FALLBACK_COMPLETE' if done else 'FALLBACK_SPIN_TIMEOUT')
                        if failed:
                            if a.gate and os.path.isfile(a.gate): os.unlink(a.gate)
                            gate=False
                        else:
                            with motion.get_lock():
                                motion[2]+=1.; motion[3]+=1.; resume_epoch=motion[2]
                else:
                    blocked=guard is not None and guard.blocked and gate
                    if fast is not None:
                        if new and fresh: fast.update(cmd,latest[2]-getattr(C,'CAMERA_LATENCY_S',0.),motors)   # route + its EXPOSURE time (arrival - camera latency)
                        if blocked:
                            if pause_t is None:
                                pause_t=now; print('OBSTACLE: stopped ('+guard.reason+'); waiting for it to be removed',flush=True)
                        else:
                            if pause_t is not None:
                                fast.resume_after_pause(now-pause_t,motors); print('OBSTACLE removed: following the line again',flush=True)
                                pause_t=None
                            cmd=fast.command(cmd,motors)      # re-steer on the newest route at the CURRENT pose
                    if blocked:
                        cmd=Command(mode='OBSTACLE'); lost_frames=None
                    else:
                        cmd,lost_frames=bridge_gap(cmd,ahead,gate,fresh,new,lost_frames,motors.odometer_cm)
            if red_stopped:
                fallback=None; resume_epoch=None
            if not gate:
                resume_epoch=None
            if reset_done: print('RESET accepted: press START',flush=True)
            # Enforce obstacle, arm, and freshness checks at wheel dispatch, including during a fallback turn.
            allowed=bool(gate and fresh and cmd.mode in ('FOLLOW','DASH_STRAIGHT','COAST','STRAIGHT','SPIN'))
            if guard is not None and guard.blocked and gate:
                allowed=False                     # v19: an obstacle stops the wheels in every mode (also legacy turns)
                if cmd.mode!='RED_STOP': cmd=Command(mode='OBSTACLE')
            mode='RED_STOP' if red_stopped else (cmd.mode if allowed else ('PREVIEW '+cmd.mode if not a.motors else ('DISARMED' if not gate else cmd.mode)))
            # Apply fresh commands once; independent periodic watchdog stops on stale path or closed gate.
            desired=(cmd.left,cmd.right) if allowed else (0.,0.)
            if new or desired!=motors.last or (fast is not None and allowed and cmd.mode=='FOLLOW'):   # FAST_CONTROL: every period
                sent=motors.apply(cmd,allowed=allowed)
                applied=time.monotonic()
                if new and latest is not None:
                    _,seq,t,requested,conf,npoints,ms,path_ms,ctl_ms,_,_=latest
                    if cmd.mode in ('COAST','RED_STOP','STRAIGHT','SPIN','TURN_PAUSE','FALLBACK_COMPLETE','FALLBACK_SPIN_TIMEOUT','OBSTACLE'): requested=cmd
                    writer.writerow([seq,t,mode,requested.left,requested.right,sent[0],sent[1],conf,npoints,ms['pre'],ms['infer'],ms['post'],path_ms,ctl_ms,(applied-t)*1000,max(0,seq-last_seq-1),
                                     turn_label(cmd) or getattr(latest[3],'junction',''),'%.1f'%motors.yaw_deg,'%.1f'%motors.odometer_cm,
                                     '' if guard is None or guard.cam_dist is None else '%.1f'%guard.cam_dist,
                                     '' if guard is None or guard.sonar_dist(now) is None else '%.1f'%guard.sonar_dist(now),
                                     '' if guard is None else ('STOP '+guard.reason if guard.blocked else 'clear'),
                                     # v21 diagnosis: which memory / gate acted (vision: this frame; motors: since last row)
                                     ';'.join(sorted(set(getattr(latest[3],'diag',None) or [])|_ctl.DIAG))])
                    _ctl.DIAG.clear()
                    last_seq=seq
            # Share actual sent-command odometry and arm transitions, not
            # requested steering. Red stop and manual STOP reset turn ownership.
            with motion.get_lock():
                if gate!=previous_gate: motion[2]+=1.; previous_gate=gate
                motion[0]=float(gate); motion[1]=motors.yaw_deg; motion[4]=motors.odometer_cm
            if now-last_status>=.5 or mode!=last_mode:
                age=1000*(now-latest[2]) if latest else 0.
                note=(' | move off red; press RESET' if red_visible or not fresh else ' | press RESET, then START') if red_stopped else ''
                if guard is not None:
                    note+=' | '+guard.status(now)+(' | SONAR OFF (camera only)' if sonar[2]<0 or (sonar_proc is None and getattr(C,'OBSTACLE_SONAR',False)) else '')
                atomic_text(a.status,'%s | sent L %.3f R %.3f | capture age %.0f ms'%(mode,*motors.last,age)+(' | '+turn_label(cmd) if turn_label(cmd) else '')+note)
                last_status=now; last_mode=mode
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc(); raise
    finally:
        try: motors.stop()
        # Stop the motors before joining workers and removing the gate on shutdown.
        finally:
            if stop is not None: stop.set()
            if sonar_proc is not None:
                sonar_proc.join(1.)
                if sonar_proc.is_alive(): sonar_proc.terminate()
            if worker is not None:
                worker.join(2.)
                if worker.is_alive(): worker.terminate(); worker.join(2.)
            if recv is not None: recv.close()
            if send is not None: send.close()
            if a.gate and os.path.isfile(a.gate): os.unlink(a.gate)
            log.close()
            atomic_text(a.status,'STOPPED | motors off')


if __name__=='__main__': main()
