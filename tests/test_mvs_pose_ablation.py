import importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

path=Path(__file__).resolve().parents[1]/"scripts/experiments/prepare_mvs_pose_ablation.py"
spec=importlib.util.spec_from_file_location("mvs_pose_ablation",path)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_oracle_scale_and_rotation():
    rng=np.random.default_rng(21)
    x=rng.normal(size=(40,3))
    Q=Rotation.from_euler("xyz",[12,-8,2],degrees=True).as_matrix()
    s=20.5;b=np.array([3.,-2.,5.])
    y=s*x@Q.T+b
    got,R,t,_=m.umeyama(x,y)
    np.testing.assert_allclose(got,s,atol=1e-12)
    np.testing.assert_allclose(R,Q,atol=1e-12)
    np.testing.assert_allclose(t,b,atol=1e-12)


def test_fixed_pose_ray_intersection():
    C=np.array([[0.,0.,0.],[1.,0.,0.],[2.,.2,0.]])
    p=np.array([.4,.8,12.])
    d=p-C;d/=np.linalg.norm(d,axis=1,keepdims=True)
    np.testing.assert_allclose(m.triangulate(C,d,1.),p,atol=1e-10)
    assert m.triangulate(C,np.tile([0.,0.,1.],(3,1)),1.) is None


def test_camera_from_lidar_anchor_relation():
    R=Rotation.from_euler("xyz",[[0,0,0],[0,0,10],[0,2,30]],degrees=True).as_matrix()
    L=m.pose_array(R,np.array([[0,0,0],[1,0,0],[2,1,0]]))
    X=np.eye(4);X[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
    X[:3,3]=[.2,.3,.4]
    C=m.anchor_relative(L@np.linalg.inv(X),1)
    np.testing.assert_allclose(C[1],np.eye(4),atol=1e-12)
    np.testing.assert_allclose(C,X@ m.anchor_relative(L,1)@np.linalg.inv(X),atol=1e-12)
