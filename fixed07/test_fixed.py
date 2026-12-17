"""Synthetic parser fixtures only, not calibration measurements."""
from audit_fixed import *
import unittest

def fixture(case):
    with (HERE/'baseline.csv').open() as f:
        b={r['point']:r for r in csv.DictReader(f) if r['case']==case}
    gt=b['x0']
    for d in DIV:
        for k,r in b.items():
            if k=='x0' and d!=1:
                continue
            name=k if k=='x0' else f'{k}_{d}'
            x=float(r['loss'])
            yield f"PAIR {name} 0 {x} 0 0 {x} 0 {x} {gt['ca_valid']} {gt['cba_valid']} 885 0 0 0 0"
            yield 'SUPPORT '+' '.join(r[t] for t in SUP)
            yield f'MSCORE {name} {x} 1'

class Tests(unittest.TestCase):
    def test_replay(self):
        for c in ['M2_gt','M3_gt']:
            data=parse(c,fixture(c))
            self.assertEqual(len(list(gradients(data))),24)
            self.assertTrue(all(r['selection_delta']==0 for r in data.values()))
    def test_reject(self):
        lines=list(fixture('M2_gt'))
        for i,old,new in [(0,' 885 ',' 884 '),(0,' 0 ',' 1 '),(5,' 1',' 0')]:
            rows=lines.copy()
            rows[i]=rows[i].replace(old,new,1)
            with self.assertRaises(ValueError):
                parse('M2_gt',rows)
        with self.assertRaises(ValueError):
            parse('M2_gt',lines[:-1])

if __name__=='__main__':
    unittest.main()
