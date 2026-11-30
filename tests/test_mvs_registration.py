import importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

path=Path(__file__).resolve().parents[1]/"scripts/experiments/run_mvs_registration.py"
spec=importlib.util.spec_from_file_location("mvs5",path)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_left_jacobian():
    rng=np.random.default_rng(11)
    p=rng.normal(size=(30,3))
    n=rng.normal(size=p.shape)
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    lever=10.
    J=m.jacobian(p,n,lever)
    eps=1e-6
    for j in range(6):
        dx=np.zeros(6); dx[j]=eps
        plus=m.xyz_transform(p,m.update(np.eye(4),dx,lever))
        minus=m.xyz_transform(p,m.update(np.eye(4),-dx,lever))
        fd=np.einsum("ij,ij->i",(plus-minus)/(2*eps),n)
        np.testing.assert_allclose(J[:,j],fd,atol=1e-8)


def test_gt_relative_anchor_and_frame():
    X=np.eye(4)
    X[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
    X[:3,3]=[.2,.1,0.]
    poses=np.repeat(np.eye(4)[None],2,axis=0)
    poses[1,:3,3]=[1.,0.,0.]
    np.testing.assert_allclose(m.gt_relative_lidar(poses,0,0,X),np.eye(4),atol=1e-12)
    np.testing.assert_allclose(m.gt_relative_lidar(poses,0,1,X)[:3,3],[0.,-1.,0.],atol=1e-12)


def test_icp_recovers_small_transform():
    rng=np.random.default_rng(2026)
    n=rng.normal(size=(2500,3))
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    # Unequal axis radii provide non-spherical rotation constraints.
    axes=np.array([2.,3.,4.])
    target=n*axes
    normal=n/axes
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    true=np.eye(4)
    true[:3,:3]=Rotation.from_euler("xyz",[2.,-1.,1.],degrees=True).as_matrix()
    true[:3,3]=[.12,-.08,.06]
    source=m.xyz_transform(target,np.linalg.inv(true))
    for method in ("plane","point"):
        Y,_=m.icp(source,target,normal,np.eye(4),method=method,iterations=40)
        assert np.linalg.norm(Y[:3,3]-true[:3,3])<.04
        assert np.linalg.norm(Rotation.from_matrix(Y[:3,:3]@true[:3,:3].T).as_rotvec())<.03


def test_single_plane_is_rank_deficient():
    xy=np.random.default_rng(2).normal(size=(100,2))
    p=np.column_stack([xy,np.ones(100)])
    n=np.tile([0.,0.,1.],(100,1))
    s=m.spectrum(m.jacobian(p,n,10.),np.ones(100),10.)
    assert s["rank_rel_1pct"]==3


def test_native_open3d_icp_recovers_transform():
    import pytest
    pytest.importorskip("open3d")
    rng=np.random.default_rng(20261130)
    u=rng.normal(size=(2500,3))
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    axes=np.array([2.,3.,4.])
    target=u*axes
    normals=u/axes
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    true=np.eye(4)
    true[:3,:3]=Rotation.from_euler("xyz",[2.,-1.,1.],degrees=True).as_matrix()
    true[:3,3]=[.12,-.08,.06]
    source=m.xyz_transform(target,np.linalg.inv(true))
    for method in ("o3d_plane","o3d_huber","o3d_point"):
        Y,trace=m.icp_open3d(source,target,normals,np.eye(4),method=method,iterations=50)
        assert len(trace)==3
        assert all(s["status"]=="native_returned" for s in trace)
        assert np.linalg.norm(Y[:3,3]-true[:3,3])<.04
        assert np.linalg.norm(Rotation.from_matrix(Y[:3,:3]@true[:3,:3].T).as_rotvec())<.03


def test_split_similarity_preserves_physical_geometry():
    rng=np.random.default_rng(72)
    p=rng.normal(size=(30,3))
    X=np.eye(4)
    X[:3,:3]=Rotation.from_euler("xyz",[2.,-1.,1.],degrees=True).as_matrix()
    X[:3,3]=[.12,-.08,.06]
    S=X.copy()
    S[:3,:]*=1.04
    Y,k=m.split_similarity(S)
    np.testing.assert_allclose(Y,X,atol=1e-10)
    np.testing.assert_allclose(k,1/1.04,atol=1e-10)
    np.testing.assert_allclose(k*m.xyz_transform(p,S),m.xyz_transform(p,Y),atol=1e-10)


def test_native_sim3_recovers_mvs_scale_and_extrinsic():
    import pytest
    pytest.importorskip("open3d")
    rng=np.random.default_rng(73)
    u=rng.normal(size=(3000,3))
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    p=u*np.array([2.,3.,4.])
    n=u/np.array([2.,3.,4.])
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    X=np.eye(4)
    X[:3,:3]=Rotation.from_euler("xyz",[1.,-.5,.7],degrees=True).as_matrix()
    X[:3,3]=[.06,-.04,.03]
    target=1.025*m.xyz_transform(p,X)
    Y,trace=m.icp_open3d(p,target,n@X[:3,:3].T,np.eye(4),
                         method="o3d_sim3",stages=((.05,.5),),iterations=100)
    assert trace[-1]["status"]=="native_returned"
    assert abs(trace[-1]["mvs_scale_multiplier"]-1/1.025)<.005
    assert np.linalg.norm(Y[:3,3]-X[:3,3])<.02
    assert np.linalg.norm(Rotation.from_matrix(Y[:3,:3]@X[:3,:3].T).as_rotvec())<.02


def test_registration_direction_conversion():
    X=np.eye(4)
    X[:3,:3]=Rotation.from_euler("xyz",[2.,-1.,1.],degrees=True).as_matrix()
    X[:3,3]=[.12,-.08,.06]
    k=1.035
    forward=X.copy()
    forward[:3,:]/=k
    reverse=np.linalg.inv(forward)
    for direction,S in (("lidar_to_camera",forward),("camera_to_lidar",reverse)):
        Y,scale=m.registration_to_physical(S,direction,True)
        np.testing.assert_allclose(Y,X,atol=1e-10)
        np.testing.assert_allclose(scale,k,atol=1e-10)
    Y,scale=m.registration_to_physical(np.linalg.inv(X),"camera_to_lidar",False)
    np.testing.assert_allclose(Y,X,atol=1e-10)
    assert scale==1.


def test_native_reverse_point_and_sim3():
    import pytest
    pytest.importorskip("open3d")
    rng=np.random.default_rng(83)
    u=rng.normal(size=(3000,3))
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    p=u*np.array([2.,3.,4.])
    n=u/np.array([2.,3.,4.])
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    X=np.eye(4)
    X[:3,:3]=Rotation.from_euler("xyz",[1.,-.5,.7],degrees=True).as_matrix()
    X[:3,3]=[.06,-.04,.03]
    for method,k in (("o3d_point",1.),("o3d_sim3",1./1.025)):
        q=m.xyz_transform(p,X)/k
        Y,trace=m.icp_open3d(p,q,n@X[:3,:3].T,np.eye(4),
                            method=method,stages=((.05,.30),),iterations=100,
                            direction="camera_to_lidar")
        assert trace[-1]["status"]=="native_returned"
        assert abs(trace[-1]["mvs_scale_multiplier"]-k)<.005
        assert np.linalg.norm(Y[:3,3]-X[:3,3])<.02
        assert np.linalg.norm(Rotation.from_matrix(Y[:3,:3]@X[:3,:3].T).as_rotvec())<.02
        assert trace[-1]["gate_units"]=="metric_lidar_m"
        np.testing.assert_allclose(trace[-1]["final_T_camera_lidar"],Y,atol=1e-10)
