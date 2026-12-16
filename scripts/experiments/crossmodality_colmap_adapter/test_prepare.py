import sys,struct,tempfile,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parent)); import prepare as p
from types import SimpleNamespace
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp); model=d/'model';model.mkdir(); n=30
 # Identity extrinsic, metric poses with 2 m per arbitrary unit, all 30 frames observe same 2 points.
 with (model/'cameras.bin').open('wb') as f:f.write(struct.pack('<QiiQQ4d',1,1,1,1241,376,700,700,600,180))
 with (model/'images.bin').open('wb') as f:
  f.write(struct.pack('<Q',n))
  for i in range(n):
   f.write(struct.pack('<i7di',i+1,1,0,0,0,-i*.1,0,0,1));f.write(f'{i:06d}.png'.encode()+b'\0');f.write(struct.pack('<Q',3));f.write(struct.pack('<ddqddqddq',100,200,1,101,202,2,120,204,-1))
 with (model/'points3D.bin').open('wb') as f:
  f.write(struct.pack('<Q',2))
  for k in (1,2):
   f.write(struct.pack('<Q3d3BdQ',k,k,1,10,0,0,0,0,n));f.write(b''.join(struct.pack('<ii',i+1,k-1) for i in range(n)))
 L=d/'glim.txt'; arr=np.zeros((1091,8));arr[:,0]=np.arange(len(arr))*.1;arr[:,1]=np.arange(len(arr))*.2;arr[:,7]=1;np.savetxt(L,arr)
 kitti=d/'kitti';seq=kitti/'data_odometry_calib/sequences/07';seq.mkdir(parents=True);np.savetxt(seq/'times.txt',np.arange(1101)*.1)
 K=np.array([[700,0,600,0],[0,700,180,0],[0,0,1,0]])
 (seq/'calib.txt').write_text('P0: '+' '.join(map(str,K.ravel()))+'\nP2: '+' '.join(map(str,K.ravel()))+'\nTr: '+' '.join(map(str,np.eye(4)[:3].ravel()))+'\n')
 scans=kitti/'data_odometry_velodyne/sequences/07/velodyne';scans.mkdir(parents=True)
 for i in range(1101):
  with (scans/f'{i:06d}.bin').open('wb') as f:f.truncate(16*100000)
 arc=d/'archive';arc.mkdir();(arc/'config.json').write_text(json.dumps(dict(sfm=str(model),glim=str(L),lag=10,camera_index=2)))
 (arc/'segmented_handeye.json').write_text(json.dumps(dict(fit=dict(segments=[dict(image_names=[f'{i:06d}.png' for i in range(n)])]))))
 summary=d/'hard.json';summary.write_text(json.dumps(dict(sequences=[dict(sequence='07',arms=[dict(arm='HARD_T',status='ok',T_camera_lidar=np.eye(4).tolist())])])))
 src=d/'source';(src/'config').mkdir(parents=True);(src/'calib_res').mkdir();p.write_sim3(src/'calib_res/he_rb_calib_07.txt',np.eye(4),11.5)
 (src/'config/global.yml').write_text('''%YAML:1.0
---
io:
  BaseDir: old
  PointCloudDir: old
  VOFile: old
  LOFile: old
  VOIdFile: old
  ResFile: old
  init_sim3: old
  gt_sim3: old
orb:
  Vocabulary: old
  Config: old
runtime:
  max_bbeval: 5000
  cacheFile: old
  use_plane: true
''')
 out=d/'out';p.prepare(SimpleNamespace(source=src,archive=arc,hard_summary=summary,kitti=kitti,out=out,frames='native'))
 m=json.loads((out/'manifest.json').read_text());assert m['points']==2 and m['observations']==60;assert abs(m['native_scale']-2)<1e-10
 assert np.allclose(np.loadtxt(out/'slam_res/Twc.txt').reshape(n,3,4)[:,0,3]*m['scale_init'],np.arange(n)*.2)
 p.evaluate(SimpleNamespace(out=out));e=json.loads((out/'evaluation.json').read_text())[0];assert e['t_error_cm']==0 and e['r_error_deg']==0
 print('PASS: COLMAP binary parsing, track consistency, full preparation, gauge invariance, evaluation')
