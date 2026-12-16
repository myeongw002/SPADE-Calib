import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

path=Path(__file__).resolve().parents[1]/"scripts/experiments/run_mvs8_constrained.py"
spec=importlib.util.spec_from_file_location("mvs8_constrained",path)
m=importlib.util.module_from_spec(spec)
sys.path.insert(0,str(path.parent))
try:
    spec.loader.exec_module(m)
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("direction",["lidar_to_camera","camera_to_lidar"])
@pytest.mark.parametrize("axes",[[0,1,2],[0,2]])
def test_exact_camera_axis_constraints(direction,axes):
    # Wide separation and a small perturbation ensure unique correspondence.
    rng=np.random.default_rng(32)
    p=np.array(np.meshgrid(np.arange(5)*4.,np.arange(5)*4.,np.arange(5)*4.)).reshape(3,-1).T
    p+=rng.uniform(-.1,.1,p.shape)
    X=np.eye(4)
    X[:3,:3]=Rotation.from_euler("xyz",[18,-22,35],degrees=True).as_matrix()
    X[:3,3]=[.2,.1,-.3]
    target=m.xyz_transform(p,X)
    initial=X.copy()
    initial[:3,3]+=[.3,.2,-.4]
    Y,trace=m.constrained_icp(p,target,initial,axes,direction,stages=((.01,1.),),iterations=10)
    expected=initial.copy()
    expected[axes,3]=X[axes,3]
    np.testing.assert_allclose(Y,expected,atol=1e-12)
    np.testing.assert_array_equal(Y[:3,:3],initial[:3,:3])
    for row in trace[0]["iterations"]:
        assert row["after"]["clipped_rmse_m"]<=row["before"]["clipped_rmse_m"]+1e-10


def test_insufficient_correspondence_stops():
    p=np.zeros((40,3))
    p[:,0]=np.arange(40)
    X=np.eye(4)
    Y,trace=m.constrained_icp(p,p+100,X,[0,2],"lidar_to_camera",stages=((.01,.1),))
    np.testing.assert_array_equal(Y,X)
    assert trace[0]["status"]=="insufficient_correspondences"
