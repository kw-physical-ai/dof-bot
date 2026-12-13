"""Generate right-side candidates in batches, then recheck via vendor geometry."""
import numpy as np
from test1_auto import finger_points, JawClampedArm
from test1_metric_plan import reject_contact_pose
from neck_fit import tips, contact


def transforms(arm, poses):
    out = np.broadcast_to(np.eye(4), (len(poses), 4, 4)).copy()
    for i, (_, _, origin, axis, _, _) in enumerate(arm.joints[:5]):
        angle = np.deg2rad((poses[:, i]-90)*(1 if i in (0,4) else -1))
        a, b = ((0,1) if i in (0,4) else (2,0))
        rot = np.broadcast_to(np.eye(4), out.shape).copy()
        rot[:,a,a] = rot[:,b,b] = np.cos(angle)
        rot[:,b,a] = np.sin(angle)
        rot[:,a,b] = -np.sin(angle)
        out = out @ origin @ rot
    return out


def search(axis):
    arm = JawClampedArm()
    spans = tips(arm)
    zero = [90]*5
    inv = np.linalg.inv(transforms(arm, np.array([zero]))[0])
    def local(j):
        mesh = finger_points(arm, zero+[j])
        pts = np.vstack([mesh[s] for s in spans])
        return (np.c_[pts,np.ones(len(pts))] @ inv.T).T
    jaws = range(136,150)
    hulls = {j:local(j) for j in jaws}
    center = hulls[142].mean(1)
    yaw = round(90+np.degrees(np.arctan2(axis[1],axis[0])))
    base = np.indices((59,64,54)).reshape(3,-1).T + [54,0,0]
    poses = np.c_[np.full(len(base), yaw),base,np.full(len(base),90)]
    tf = transforms(arm, poses)
    delta = (tf @ center)[:,:3]-axis
    keep = (np.linalg.norm(delta[:,:2],axis=1)<15) & (abs(delta[:,2]-6)<16)
    poses = poses[keep]
    grid = np.indices((5,31)).reshape(2,-1).T - [2,15]
    poses = np.repeat(poses,len(grid),axis=0)
    poses[:,[0,4]] += np.tile(grid,(len(poses)//len(grid),1))
    ranked = []
    for block in np.array_split(poses, max(1,len(poses)//1500)):
        tf = transforms(arm,block)
        tf[:,:3,3] -= axis
        for j, hull in hulls.items():
            pts = tf[:,:3] @ hull
            z = pts[:,2]
            dist = (pts[:,0]**2 + pts[:,1]**2)
            dist[(z>=-1)|(z<=-14)] = np.inf
            n = spans[0].stop-spans[0].start
            pair = np.stack([dist[:,:n].min(1),dist[:,n:].min(1)],axis=1)
            ok = (z.min(1)>=-14.8) & (pair.min(1)>=144) & (pair.max(1)<=14.5**2)
            for q in block[ok]:
                q = q.tolist()
                try:
                    reject_contact_pose(q)
                except ValueError:
                    continue
                mesh = finger_points(arm,q+[j])-axis
                result = contact(mesh,spans)
                if result and mesh[:,2].min()>=-14.8:
                    ranked.append(dict(pose=q,score=result[0],separation=result[1],jaw=j))
            tf,block = tf[~ok],block[~ok]
            if not len(block):
                break
    return ranked, len(poses)
