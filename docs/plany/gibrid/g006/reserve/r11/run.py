"""One authorised R11 diagnostic only. Sources strictly limited to R10B §8."""
import csv
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cells

HERE=Path(__file__).resolve().parent
RES=HERE.parent
ROOT=RES.parents[4]
CARD=RES/'R11.md'
OUT=HERE/'out'
REF=RES/'r10b/out/bounds.csv'
MATRIX=RES/'r9/out/matrix.csv'
INV=RES/'inventory.csv'
ROSTER=RES/'r1/roster.csv'
CARD_SHA='43e2397adc688779727dd7a40e470160a03d92929ede38dd8db0384b178f7548'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def preflight():
    if not __debug__ or sys.argv[1:]!=['--approved-r11'] or OUT.exists():
        raise ValueError('single approved R11 diagnostic only')
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current').strip()!=b'gl3-v-gibrid':
        raise ValueError('workspace')
    assert sha(CARD.read_bytes())==CARD_SHA
    tests=subprocess.check_output([sys.executable,'-B','-W','error','-m','pytest','-q',
                                   '-p','no:cacheprovider','test_r11.py'],cwd=HERE)
    for rev,files in [('c6b68beac',[INV,ROSTER]),('6c73e397b',[CARD,MATRIX,REF])]:
        for f in files:
            assert f.read_bytes()==git('show',rev+':'+str(f.relative_to(ROOT)))
    return tests


def load():
    import numpy as np
    import pandas as pd
    inv=pd.read_csv(INV)
    roster=pd.read_csv(ROSTER)
    columns=['n','pravilo','family']
    pd.testing.assert_frame_equal(inv[columns],roster[columns],check_exact=True)
    assert len(inv)==1053 and inv.pravilo.is_unique and inv.ensemble.eq('closed').all()
    base=None
    f=np.empty((4284,1053),dtype='<f8')
    cols=['ticker','date','tp','rv']
    with (OUT/'inputs.csv').open('x') as out:
        reg=csv.writer(out,lineterminator='\n')
        reg.writerow(['j','rule','date_max','n','sha'])
        for j,r in inv.iterrows():
            rule=r.pravilo
            path=ROOT/'data/regen/gl3v_gibrid'/f'krug_{r.n}/{rule}_T2019_h22.parquet'
            p=pd.read_parquet(path,columns=cols+[rule]).sort_values(cols[:3]).reset_index(drop=True)
            if base is None:
                base=p[cols].copy()
                assert len(base)==4284 and base.ticker.nunique()==17
                assert base.groupby('ticker').size().eq(252).all()
                assert not base.duplicated(cols[:2]).any() and not base.duplicated(['ticker','tp']).any()
                assert base.notna().all(axis=None) and base.date.dt.year.eq(2019).all()
                assert base.tp.gt(base.date).all() and (base.rv>0).all() and np.isfinite(base.rv).all()
                for k in ('date','tp'):
                    assert base[k].dt.normalize().equals(base[k])
                assert len(base.groupby(['ticker',base.date.dt.quarter]))==68
            pd.testing.assert_frame_equal(base,p[cols],check_exact=True)
            f[:,j]=p[rule].to_numpy(dtype=float)
            value=sha(f[:,j].tobytes())
            assert value==roster.digest.iloc[j] and (f[:,j]>0).all() and np.isfinite(f[:,j]).all()
            reg.writerow([j,rule,str(base.date.max().date()),len(p),value])
    expected=pd.read_csv(MATRIX).set_index('decoder').loc['index','forecast_sha']
    assert sha(f.tobytes())==expected
    base[cols[:3]].to_csv(OUT/'keys.csv',index=False,mode='x')
    keys=list(zip(base.ticker,base.date.dt.date,base.tp.dt.date))
    evidence=dict(matrix_sha=expected,y_sha=sha(base.rv.to_numpy(dtype='<f8').tobytes()),
                  card_sha=CARD_SHA,revision='6c73e397b',python=sys.version)
    return keys,base.rv.to_numpy(dtype='<f8'),f,evidence


def records(out):
    with (out/'register.csv').open('x') as fp:
        print('id,period,h,attempts,pairs,numbers,kind',file=fp)
        for k,n in [('D',10),('M',10),('H',4)]:
            print(f'R11{k},T2019,22,1,1,{n},diagnostic',file=fp)


def encode(obj):
    if isinstance(obj,Q):
        return str(obj)
    raise TypeError(type(obj))


def write_bounds(out,bounds):
    with (out/'bounds.csv').open('x') as fp:
        reg=csv.writer(fp,lineterminator='\n')
        reg.writerow(['measure','lower','upper','status'])
        for key,(a,b) in bounds.items():
            status=''
            if key.endswith(('_Dminus','_D0','_Dplus')):
                status='above' if a>cells.TARGET else 'within' if b<=cells.TARGET else 'open'
            reg.writerow([key,str(a),str(b),status])


def evaluate(out,tasks,workers):
    certificates=[]
    with ProcessPoolExecutor(max_workers=workers) as pool, (out/'cells.jsonl').open('x') as fp:
        for record in pool.map(cells.cell,tasks,chunksize=1):
            print(json.dumps(record,default=encode,separators=(',',':'),allow_nan=False),file=fp,flush=True)
            certificates.append(record)
            print('cell',len(certificates),record['ticker'],record['quarter'],record['bits'],flush=True)
    return cells.combine(certificates),all(c['H']['joint'] for c in certificates)


def main():
    tests=preflight()
    OUT.mkdir(exist_ok=False)
    (OUT/'tests.txt').write_bytes(tests)
    keys,y,f,evidence=load()
    records(OUT)
    b,joint=evaluate(OUT,cells.tasks(keys,y,f),3)
    with REF.open() as fp:
        ref=next(r for r in csv.DictReader(fp) if r['measure']=='C_H')
    cells.overlap(b['C_H'],(Q(ref['lower']),Q(ref['upper'])))
    if joint:
        cells.overlap(b['R11H_rho'],cells.ZERO)
    if b['R11H_rho'][0]>0:
        assert not joint
    evidence['joint_in_every_H']=joint
    with (OUT/'certificate.json').open('x') as fp:
        json.dump(evidence,fp,indent=2)
        print(file=fp)
    write_bounds(OUT,b)
    with (OUT/'manifest.csv').open('x') as fp:
        print('path,sha256',file=fp)
        for path in [CARD,INV,ROSTER,REF,MATRIX,*sorted(HERE.glob('*.py')),*sorted(OUT.glob('*'))]:
            if path.name!='manifest.csv':
                print(path.relative_to(ROOT),sha(path.read_bytes()),sep=',',file=fp)
    print('PASS R11 internal checks. Independent verification pending.',flush=True)


if __name__=='__main__':
    main()
