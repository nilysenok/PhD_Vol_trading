"""One R9 opening. Only the R1 T2019 h22 paths in the fixed inventory."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys
import traceback
import numpy as np
import pandas as pd
from model import search,matrix_index
from precise import compile_dd,verify

HERE=Path(__file__).resolve().parent
RESERVE=HERE.parent
ROOT=RESERVE.parents[4]
OUT=HERE/'out'
KEY=['ticker','date','tp','rv']
INV=RESERVE/'inventory.csv'
ROSTER=RESERVE/'r1/roster.csv'
CARD=RESERVE/'R9.md'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(a,kind='<f8'):
    return hashlib.sha256(np.ascontiguousarray(a,dtype=kind).tobytes()).hexdigest()


def gate():
    if not __debug__ or sys.argv[1:]!=['--diagnostic-r9'] or OUT.exists():
        raise ValueError('authorization or existing output')
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError('workspace')
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT)
    if git('branch','--show-current').strip()!=b'gl3-v-gibrid':
        raise ValueError('branch')
    for f in (INV,ROSTER,CARD):
        if git('show','c6b68beac:'+str(f.relative_to(ROOT)))!=f.read_bytes():
            raise ValueError('changed '+f.name)
    tests=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',
                          'test_r9.py','test_precision.py'],cwd=HERE,text=True,
                         check=True,capture_output=True)
    return tests.stdout


def record(name,d):
    f=OUT/(name+'.csv')
    existing=f.exists()
    with f.open('a') as h:
        w=csv.DictWriter(h,fieldnames=d.keys())
        if not existing:
            w.writeheader()
        w.writerow(d)


def load():
    inv=pd.read_csv(INV)
    roster=pd.read_csv(ROSTER)
    keys=['n','pravilo','family']
    pd.testing.assert_frame_equal(inv[keys],roster[keys],check_exact=True)
    if len(inv)!=1053 or inv.pravilo.duplicated().any() or not inv.ensemble.eq('closed').all():
        raise ValueError('inventory')
    ref=inv.index[(inv.n==152)&(inv.pravilo=='H152_P22')].item()
    f=np.empty((4284,len(inv)),dtype='<f8')
    for j in [ref]+[k for k in range(len(inv)) if k!=ref]:
        rule=inv.pravilo.iloc[j]
        file=ROOT/'data/regen/gl3v_gibrid'/f'krug_{inv.n.iloc[j]}/{rule}_T2019_h22.parquet'
        p=pd.read_parquet(file,columns=KEY+[rule]).sort_values(KEY[:3]).reset_index(drop=True)
        if (len(p)!=4284 or p.ticker.nunique()!=17 or p.duplicated(KEY[:2]).any() or
                p.duplicated(['ticker','tp']).any() or p[KEY].isna().any().any() or
                not p.date.dt.year.eq(2019).all() or not p.tp.gt(p.date).all() or
                not p.tp.lt('2021').all() or not np.isfinite(p.rv).all() or not p.rv.gt(0).all()):
            raise ValueError('panel '+rule)
        if j==ref:
            base=p[KEY].copy()
        pd.testing.assert_frame_equal(base,p[KEY],check_exact=True)
        f[:,j]=p[rule].to_numpy(dtype=float)
        value=digest(f[:,j])
        if value!=roster.digest.iloc[j] or not (np.isfinite(f[:,j])&(f[:,j]>0)).all():
            raise ValueError('SHA or forecast '+rule)
        record('inputs',dict(position=j,n=inv.n.iloc[j],rule=rule,path=file.relative_to(ROOT),
                             rows=len(p),R1_sha=value,keys_match=True))
    counts=base.groupby('ticker',sort=True).size()
    if not np.array_equal(np.repeat(counts.index.to_numpy(),counts),base.ticker.to_numpy()):
        raise ValueError('order')
    counts.rename('n').to_csv(OUT/'groups.csv')
    print('inputs checked',len(inv),len(base),flush=True)
    return base.rv.to_numpy(),f,list(map(int,counts))


def one(lib,L,decoder,mode,counts):
    tag=dict(decoder=decoder,mode=mode)
    out,trace,cert=search(L,counts)
    np.savez_compressed(OUT/f'{decoder}_{mode}.npz',**cert)
    for row in trace:
        record('trace',dict(**tag,**row))
    for k in sorted({out['best_lower'],out['best_upper']}):
        if k<0:
            continue
        high=verify(lib,L,L.min(axis=1),cert,k,out['D'])
        record('precision',dict(**tag,**high))
        for key in ('dual','loss','max_lhs','info'):
            if abs(float(high[key])-trace[k][key])>1.e-10:
                raise ArithmeticError('second pass '+key)
        if k==out['best_upper'] and (float(high['loss'])>out['D'] or float(high['info'])>out['upper']):
            raise ArithmeticError('upper')
        if k==out['best_lower'] and float(high['dual'])<out['lower']:
            raise ArithmeticError('lower')
    record('summary',dict(**tag,**out))
    print(tag,out,flush=True)
    return out


def main():
    tests=gate()
    OUT.mkdir()
    (OUT/'synthetic.txt').write_text(tests)
    try:
        lib=compile_dd()
        y,f,groups=load()
        if groups!=[252]*17:
            raise ArithmeticError('all-mode row weights must be M17')
        z=y[:,None]/f
        costs=z-np.log(z)-1
        if not np.isfinite(costs).all() or costs.min()<0:
            raise ArithmeticError('loss matrix')
        for n,decoder in enumerate(('index','rank','grid'),1):
            order=matrix_index(f,decoder)
            L=np.ascontiguousarray(np.take_along_axis(costs,order,axis=1))
            if decoder!='grid':
                np.testing.assert_array_equal(L.min(1),costs.min(1))
            else:
                if not (L.min(1)>=costs.min(1)).all():
                    raise ArithmeticError('grid')
            record('matrix',dict(decoder=decoder,rows=len(y),cols=f.shape[1],index_sha=digest(order,'<i4'),
                                 loss_sha=digest(L),forecast_sha=digest(np.take_along_axis(f,order,axis=1))))
            record('registry',dict(id=f'R9.{n}',decoder=decoder,h=22,period='T2019',attempts=1,
                                   pairs=1,bounds=4,aux_bc=4,diagnostic_numbers=8,full=0,forecast=0))
            common=one(lib,L,decoder,'all',[len(y)])
            byname=one(lib,L,decoder,'ticker',groups)
            if byname['lower']>common['upper'] or byname['c']>common['c']+1e-12:
                raise ArithmeticError('conditioning')
        files=[CARD,INV,ROSTER,*HERE.glob('*.py'),*HERE.glob('*.c'),*OUT.glob('*')]
        for p in sorted(files):
            record('manifest',dict(path=p.relative_to(ROOT),sha256=sha(p)))
    except Exception:
        (OUT/'error.txt').write_text(traceback.format_exc())
        raise


if __name__=='__main__':
    main()
