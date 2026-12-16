from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import run
import patch


class AdapterTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = src = Path(tmp.name)
        (src/'slam_res').mkdir()
        (src/'config').mkdir()
        (src/'config/global.yml').write_text('io:\n  gt_sim3: old\nruntime:\n  use_cache: true\n')
        (src/'calib.txt').write_text('P0: 1 0 0 0 0 1 0 0 0 0 1 0\nP2: 1 0 0 0.1 0 1 0 0 0 0 1 0\nTr: 1 0 0 0 0 1 0 0 0 0 1 0\n')
        ids = np.arange(45)*2+1
        X = np.eye(4).tolist()
        arc, summary = src/'segmented_handeye.json', src/'hard.json'
        segs = [dict(image_names=[f'{i:06d}.png' for i in group]) for group in np.split(ids,3)]
        run.base.dump(arc,dict(fit=dict(segments=segs)))
        arm = dict(arm='HARD_T',status='ok',scales=[2,None,4],active_segments=[0,2],T_camera_lidar=X)
        run.base.dump(summary,dict(sequences=[dict(sequence='07',boundaries=[0,15,30,45],arms=[arm])]))
        run.base.dump(src/'manifest.json',dict(sequence='07',camera_index=2,frame_set='native',
            frame_ids=ids.tolist(),gauge_multiplier=0.5,T_camera_lidar=X,calib=str(src/'calib.txt'),
            hashes={str(p):run.base.sha(p) for p in (arc,summary)}))
        C = np.tile(np.eye(4),(45,1,1))
        C[:,0,3] = np.arange(45)*0.5
        L = np.tile(np.eye(4),(90,1,1))
        L[ids,0,3] = np.r_[2*np.arange(15), 1000*np.arange(15), 4*np.arange(15)]
        for name, poses in [('glim_07',L),('Twc',C)]:
            np.savetxt(src/'slam_res'/f'{name}.txt',poses[:,:3].reshape(-1,12))

    def test_all(self):
        plan = run.load_plan(self.src)
        self.assertAlmostEqual(plan[-1],6)
        for arm in run.ARMS:
            for start in ('he','gt'):
                out = self.src/(arm+start)
                run.prepare(self.src,out,plan,arm,start,True)
                rows = np.loadtxt(out/'segments.txt')
                multi = arm not in ('M1','M2')
                np.testing.assert_allclose(rows[::15,2],[4,0,8] if multi else [6,0,6])
                np.testing.assert_array_equal(rows[::15,1],[0,-1,2])
                X,_ = run.base.sim3(out/'calib_res/init.txt')
                self.assertAlmostEqual(X[0,3],0.1 if start=='gt' else 0)
                self.assertEqual(run.read(out/'manifest.json')['dimension'],7 if arm=='M1' else 6)
                self.assertIn('audit_only: true',(out/'config/global.yml').read_text())

    def test_changed_summary(self):
        (self.src/'hard.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Changed input'):
            run.load_plan(self.src)

    def test_header(self):
        header = Path(__file__).resolve().parents[1]/'crossmodality_colmap_adapter/colmap_iba_adapter.hpp'
        patched = patch.patch_header(header.read_text())
        self.assertIn('frames[i].segment==frames[j].segment',patched)
        with self.assertRaises(RuntimeError):
            patch.patch_header(patched)


if __name__=='__main__':
    unittest.main()
