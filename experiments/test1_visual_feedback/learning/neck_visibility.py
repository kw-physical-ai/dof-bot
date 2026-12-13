"""Approximate self-occlusion screening. Silhouettes do not prove contact."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from test1_auto import JawClampedArm
from test1_metric_plan import transform

def visibility(arm, cam, q):
 frames={"base_link":np.eye(4)};links={};angles=np.deg2rad((np.asarray(q)-[90,90,90,90,90,30])*[1,-1,-1,-1,1,.6])
 R=cv2.Rodrigues(np.array(cam['camera_rvec']))[0];t=np.array(cam['camera_tvec_mm'])
 for i,(n,parent,org,ax,mul,pts) in enumerate(arm.joints):
  mat=frames[parent]@org@transform([0,0,0],cv2.Rodrigues(ax*angles[min(i,5)]*mul)[0]);frames[n]=mat
  xyz=(mat@pts)[:3].T
  dep=((R@xyz.T).T+t)[:,2]
  pix=cv2.projectPoints(xyz.copy(),np.array(cam['camera_rvec']),t,np.array(cam['camera_matrix']),None)[0].reshape(-1,2)
  links[n]=dep,pix
 out=[]
 for n in ['Rlink2_Link','Llink2_Link']:
  depth,pix=links[n];mask=np.zeros((480,640),np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(pix.astype(np.int32)),1)
  total=mask.sum()
  for other,(od,op) in links.items():
   if n==other or od.min()>depth.mean():continue
   v=op[od<depth.mean()]
   if len(v)>2:cv2.fillConvexPoly(mask,cv2.convexHull(v.astype(np.int32)),0)
  out.append(round(float(mask.sum()/max(1,total)),2))
 return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path)
    parser.add_argument("search", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    cam = json.loads(args.camera.read_text())
    search = json.loads(args.search.read_text())
    arm = JawClampedArm()
    rows = [dict(pose=c["pose"], visible_fraction=visibility(arm,cam,c["pose"]+[30]))
            for c in search["candidates"]]
    count = sum(min(r["visible_fraction"]) > 0 for r in rows)
    print(f"{count} / {len(rows)} with both finger silhouettes at least partly visible")
    args.result.write_text(json.dumps(dict(both_visible=count,rows=rows),indent=2))
