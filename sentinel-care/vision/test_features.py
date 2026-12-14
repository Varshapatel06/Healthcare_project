import sys, math, json, threading, time, types, subprocess
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import *

# --- V6 face features
calm = {n:0.05 for n in ["browDownLeft","browDownRight","eyeSquintLeft","eyeSquintRight","eyeBlinkLeft","eyeBlinkRight","mouthStretchLeft","mouthStretchRight","mouthUpperUpLeft","mouthUpperUpRight","cheekSquintLeft","cheekSquintRight","noseSneerLeft","noseSneerRight"]}
pain = {k:0.6 for k in calm}
fc, fp = face_features(calm), face_features(pain)
print("face calm", fc); print("face pain", fp)
assert fp["grimace"] > fc["grimace"]*5

# --- V8/V9 movement, near vs far
def body(scale, cx, cy, dx=0, hand=0, head=0):
    pts=[(cx,cy,0.0)]*33
    pts=[list(p) for p in pts]
    sw=0.3*scale
    for i in range(33): pts[i]=[cx, cy, 0.9]
    pts[11]=[cx-sw/2,cy,0.9]; pts[12]=[cx+sw/2,cy,0.9]
    for i in HANDS: pts[i]=[cx+hand*scale, cy+0.3*scale, 0.9]
    for i in HEAD: pts[i]=[cx+head*scale, cy-0.3*scale, 0.9]
    return [(x+dx*scale,y,v) for x,y,v in pts]
def run(scale, hand_amp=0, head_amp=0):
    tr=MotionTracker(); out=[]
    for f in range(30):
        t=f/30; s=math.sin(f)
        r=tr.update(body(scale,0.5,0.5,hand=hand_amp*s,head=head_amp*s),t)
        if r: out.append(r)
    return {k:sum(o[k] for o in out)/len(out) for k in MOVE_FEATURES}
near, far = run(1.0, hand_amp=0.05), run(0.5, hand_amp=0.05)
print("near", near); print("far ", far)
assert abs(near["hand_motion"]-far["hand_motion"])/near["hand_motion"] < 0.05
still=run(1.0); headturn=run(1.0, head_amp=0.05)
assert still["motion_energy"]==0 and headturn["head_motion"]>0 and headturn["hand_motion"]==0

# --- V10/V11 aggregation + quality
a=SecondAggregator()
for i in range(20): a.add(120, fc, True, near)
(ff,fq),(mf,mq)=a.flush(); assert fq=="ok" and mq=="ok"
for i in range(20): a.add(120, None if i<15 else fc, True, near)
(ff,fq),_=a.flush(); assert fq=="no_face" and ff is None
for i in range(20): a.add(20, fc, True, near)
(ff,fq),(mf,mq)=a.flush(); assert fq=="low_light" and mq=="low_light" and ff is None and mf is None
for i in range(20): a.add(120, fc, False, None)
_,(mf,mq)=a.flush(); assert mq=="no_body" and mf is None
print("feature tests passed")
