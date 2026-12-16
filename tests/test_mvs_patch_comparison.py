import importlib.util
from pathlib import Path
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/experiments/run_mvs_patch_comparison.py"
spec = importlib.util.spec_from_file_location("mvs4", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_dense_binary_layout(tmp_path):
    data = np.arange(18, dtype="<f4").reshape(2, 3, 3)
    path = tmp_path / "normal.bin"
    path.write_bytes(b"3&2&3&" + data.transpose(2, 0, 1).tobytes())
    np.testing.assert_array_equal(m.read_dense(path, 3), data)


def test_view_geometry_scale_and_translation():
    d = np.full((3, 3), 2.)
    n = np.broadcast_to([0., 0., -1.], (3,3,3))
    camera = (3,3,(2.,2.,1.,1.))
    R = np.eye(3)
    p, nn, valid = m.view_geometry(d,n,camera,R,np.array([1.,0,0]),
                                   R,np.zeros(3),3.,1)
    assert valid.all()
    np.testing.assert_allclose(p[1,1],[-3.,0.,6.])
    np.testing.assert_allclose(nn[1,1],[0.,0.,-1.])


def test_small_z_plane_recovery():
    y,z = np.meshgrid(np.linspace(-1,1,25),np.linspace(4,8,40))
    wall = np.column_stack([np.full(y.size,4.),y.ravel(),z.ravel()])
    x,y = np.meshgrid(np.linspace(-1,1,12),np.linspace(-1,1,12))
    front = np.column_stack([x.ravel(),y.ravel(),np.full(x.size,12.)])
    p = np.vstack([wall,front])
    n = np.repeat([[1.,0,0],[0.,0,-1.]],[len(wall),len(front)],axis=0)
    cfg = m.Settings(min_points=40,iterations=128,max_planes=3)
    ids = np.arange(len(p))
    for method in (m.p2,m.p3):
        rows = method(p,n,ids,cfg)
        assert any(abs(r["normal"][2])>.99 for _,r in rows)


def test_local_patch_rejects_mixed_geometry():
    x,y=np.meshgrid(np.linspace(-1,1,10),np.linspace(-1,1,10))
    q=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,5.)])
    n=np.tile([0.,0.,-1.],(len(q),1))
    hit=m.local_patch(q,n,m.Settings(),np.random.default_rng(4))
    assert hit is not None
    assert len(hit[0])==100
    assert abs(hit[1][2])>.99
