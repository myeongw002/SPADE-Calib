"""Run from SPADE-Calib root. The adapter is bundled under fixed07/scripts."""
import argparse, csv, math, re, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'scripts/experiments/crossmodality_multiscale_adapter'))
import run
IMAGE='crossmodality-calib:fixed07'
AXES='tx ty tz rx ry rz'.split()
DIV=(1,2,4,8)
KEYS='dyn_ca dyn_cba dyn_he fix_ca fix_cba fix_he fix_loss fix_ca_n fix_cba_n fix_he_n outside behind ca_over cba_over'.split()
SUP='ca_valid ca_total cba_valid cba_total he_pairs'.split()

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def parse(case,lines):
    data={}
    support=pair=None
    for line in lines:
        if line.startswith('PAIR '):
            _,name,*v=line.split()
            check(len(v)==len(KEYS) and pair is None,'Malformed pair')
            pair=dict(zip(KEYS,[float(x) for x in v[:7]]+[int(x) for x in v[7:]]))
        elif line.startswith('SUPPORT '):
            support=list(map(int,re.findall(r'\d+',line)))
        elif line.startswith('MSCORE '):
            _,point,score,ok=line.split()
            check(pair is not None and point==name and point not in data and support and len(support)==5,'Log order')
            row=dict(case=case,point=point,dyn_loss=float(score),feasible=int(ok),**dict(zip(SUP,support)),**pair)
            check(all(math.isfinite(v) for v in list(row.values())[2:]),'Nonfinite score')
            data[point]=row
            support=pair=None
    check(set(data)=={'x0'}|{f'{s}{a}_{d}' for d in DIV for a in AXES for s in '+-'},'Expected 49 points')
    gt=data['x0']
    for key in ('loss','ca','cba','he'):
        check(math.isclose(gt['dyn_'+key],gt['fix_'+key],rel_tol=1e-8,abs_tol=1e-9),'GT mismatch '+key)
    for r in data.values():
        for k,n in zip(('ca','cba','he'),('ca_valid','cba_valid','he_pairs')):
            check(r['fix_'+k+'_n']==gt[n]>0,'Frozen count drift')
        for mode in ('dyn','fix'):
            r[mode+'_delta']=r[mode+'_loss']-gt[mode+'_loss']
        r['selection_delta']=r['dyn_delta']-r['fix_delta']
    with (HERE/'baseline.csv').open() as f:
        baseline=[r for r in csv.DictReader(f) if r['case']==case]
    check(len(baseline)==13,'Reference missing')
    for b in baseline:
        p=b['point']
        r=data[p if p=='x0' else p+'_1']
        check(all(int(b[k])==r[k] for k in SUP+['feasible']) and math.isclose(float(b['loss']),r['dyn_loss'],rel_tol=1e-7),case+' baseline mismatch '+p)
    return data

def gradients(data):
    for a in AXES:
        for d in DIV:
            h=(0.05 if a[0]=='t' else 0.1)/d
            l,r=[data[f'{s}{a}_{d}'] for s in '-+']
            out=dict(case=l['case'],axis=a,step=h,unit='m' if a[0]=='t' else 'deg')
            for k in ('dyn_loss','fix_loss','dyn_ca','fix_ca','dyn_cba','fix_cba','dyn_he','fix_he'):
                out[k+'_slope']=(r[k]-l[k])/(2*h)
            out['selection_slope']=out['dyn_loss_slope']-out['fix_loss_slope']
            yield out

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--out',type=Path,default=Path('outputs/ms07_fixed'))
    args=p.parse_args()
    src=args.base.resolve() if args.base else run.discover()
    plan=run.load_plan(src)
    scans=Path(plan[0]['scans']).resolve(strict=True)
    root=args.out.resolve()
    if root.exists():
        raise FileExistsError('Choose a fresh --out directory')
    subprocess.run(['docker','build','-t',IMAGE,str(HERE)],check=True)
    root.mkdir(parents=True)
    rows,slopes=[],[]
    for arm in ('M2','M3'):
        out=root/(arm+'_gt')
        run.prepare(src,out,plan,arm,'gt',True)
        run.launch(src,out,IMAGE,scans)
        data=parse(out.name,(out/'logs/run.log').read_text(errors='replace').splitlines())
        rows.extend(data.values())
        slopes.extend(gradients(data))
    save(root/'paired.csv',rows)
    save(root/'slopes.csv',slopes)
    print('Verified 26 baseline points and both frozen origins.',root)
    for s in slopes:
        if s['axis'] in ('rx','rz'):
            print(s['case'],s['axis'],s['step'],s['unit'],'dynamic/fixed slopes',s['dyn_loss_slope'],s['fix_loss_slope'])

if __name__=='__main__':
    main()
