import importlib.util
from pathlib import Path
import sys
import numpy as np

path=Path(__file__).resolve().parents[1]/"scripts/experiments/run_mvs8_dependency.py"
spec=importlib.util.spec_from_file_location("mvs8_dependency",path)
m=importlib.util.module_from_spec(spec)
sys.path.insert(0,str(path.parent))
try:
    spec.loader.exec_module(m)
finally:
    sys.path.pop(0)


def test_perturbations_preserve_other_components():
    gt=np.eye(4)
    gt[:3,3]=[.1,.2,.3]
    arms=m.make_inputs(gt,gt,gt)
    np.testing.assert_allclose(arms["D3_xp"][:3,3]-gt[:3,3],[.3,0,0])
    np.testing.assert_allclose(arms["D3_zm"][:3,3]-gt[:3,3],[0,0,-.3])
    np.testing.assert_allclose(arms["D4_yp"][:3,3],gt[:3,3])
    assert np.isclose(m.Rotation.from_matrix(arms["D4_yp"][:3,:3]).magnitude(),np.deg2rad(1))


def test_input_error_contraction_and_identity():
    gt=np.eye(4)
    x=gt.copy(); x[0,3]=.3
    y=gt.copy(); y[0,3]=.15
    half=m.error_summary(x,y,gt)
    assert np.isclose(half["translation_norm_ratio"],.5)
    assert np.isclose(half["translation_retained_input_component"],.5)
    assert np.isclose(half["translation_orthogonal_output_error"],0.)
    same=m.error_summary(x,x,gt)
    assert np.isclose(same["translation_norm_ratio"],1.)
    assert same["rotation_norm_ratio"] is None
    assert m.error_summary(gt,y,gt)["translation_norm_ratio"] is None


def test_orthogonal_error_and_signed_gain():
    gt=np.eye(4)
    x=gt.copy(); x[2,3]=.3
    y=gt.copy(); y[:3,3]=[.4,0,-.15]
    row=m.error_summary(x,y,gt)
    assert np.isclose(row["translation_retained_input_component"],-.5)
    assert np.isclose(row["translation_orthogonal_output_error"],.4)
    assert row["translation_norm_ratio"]>1
