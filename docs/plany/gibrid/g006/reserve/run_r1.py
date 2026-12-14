"""One diagnostic opening under signed R1. Never print row-level optima."""
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from geometry import digest,duplicates,run_geometry
from diagnostics import measurements,groups,families,registration

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1]
ROOT = DOC.parents[2]
DATA = ROOT/'data/regen/gl3v_gibrid'
KEY = ['ticker','date','tp','rv']
COLS = dict(roster='n pravilo family digest first',close='left right',
    rank='period subset matrix kind p trace entropy participation k90 space',
    spectrum='period subset matrix kind k value',constants='period subset matrix pravilo',
    clusters='subset matrix pravilo cluster size',transfer='matrix fraction',
    groups='axis key n dates mass B H J below above',
    families='family half state n dates ratio delta persistent',
    pairs='left right corr gain',registry='id period h statistic value reason')


def check_frame(p):
    p = p.sort_values(KEY[:3]).reset_index(drop=True)
    if p.duplicated(KEY[:2]).any() or p.duplicated(['ticker','tp']).any() or p[KEY].isna().any().any():
        raise ValueError('keys')
    if not (p.tp.gt(p.date).all() and p.date.dt.year.eq(2019).all() and p.tp.lt('2021').all()):
        raise ValueError('dates')
    if not (np.isfinite(p.rv)&p.rv.gt(0)).all():
        raise ValueError('RV')
    return p


def read():
    inventory = pd.read_csv(HERE/'inventory.csv')
    if not inventory.ensemble.eq('closed').all() or len(inventory)!=1053:
        raise ValueError('R0')
    def panel(n,rule,cols):
        path = DATA/f'krug_{n}/{rule}_T2019_h22.parquet'
        return check_frame(pd.read_parquet(path,columns=KEY+cols))
    base = panel(152,'H152_P22',['state','H152_P22'])
    if len(base)!=4284 or base.ticker.nunique()!=17:
        raise ValueError('coverage')
    f = np.empty((len(base),len(inventory)))
    for i,(n,rule) in enumerate(zip(inventory.n,inventory.pravilo)):
        p = panel(n,rule,[rule])
        pd.testing.assert_frame_equal(base[KEY],p[KEY],check_exact=True)
        f[:,i] = p[rule].to_numpy(dtype=float)
    if not ((f>0)&np.isfinite(f)).all():
        raise ValueError('forecast')
    return base,inventory,f


def results(base,inventory,f,cache):
    out = {k:[] for k in COLS}
    ref = base.H152_P22.to_numpy()
    names = inventory.pravilo.to_numpy(dtype=str)
    w = 1/(base.ticker.nunique()*base.groupby('ticker').rv.transform('size').to_numpy())
    matrices,raw,measure = measurements(base,f,ref)
    first,close = duplicates(f,matrices['X'])
    out['roster'] = [(n,names[i],clan,digest(f[:,i]),names[first[i]])
                     for i,(n,clan) in enumerate(zip(inventory.n,inventory.family))]
    out['close'] = [(names[i],names[j]) for i,j in close]
    out['groups'],half,state = groups(base,ref,w,measure)
    out['families'],out['pairs'] = families(base,inventory.family.to_numpy(),w,raw,f,
                                            matrices['D'],measure[:,0],half,state)
    run_geometry(out,cache,matrices,w,names,half,first)
    out['registry'] = registration(out)
    return {k:pd.DataFrame(out[k],columns=cols.split()) for k,cols in COLS.items()}


def emit(frames,cache,folder):
    rows = []
    def add(f,n,cells):
        rows.append((str(f.relative_to(ROOT)),hashlib.sha256(f.read_bytes()).hexdigest(),n,cells))
    for k,t in frames.items():
        path = folder/(k+'.csv')
        t.to_csv(path,mode='x',index=False)
        add(path,len(t),t.size)
    for f in sorted(cache.glob('*.npz')):
        with np.load(f,allow_pickle=False) as data:
            add(f,sum(len(a) for a in data.values()),sum(a.size for a in data.values()))
    pd.DataFrame(rows,columns=['file','sha256','rows','cells']).to_csv(
        folder/'manifest.csv',mode='x',index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--approved-r1',action='store_true',required=True)
    parser.parse_args()
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT).strip()
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current')!=b'gl3-v-gibrid':
        raise ValueError('branch')
    for f in ['R1.md','R1_FILES.md','inventory.csv']:
        path = HERE/f
        if git('show','28c8f8182:'+str(path.relative_to(ROOT)))!=path.read_bytes().strip():
            raise ValueError(f)
    for args in [['inventory.py','--check'],['-m','pytest','-q','-p','no:cacheprovider','test_r1.py']]:
        subprocess.run([sys.executable,'-B',*args],cwd=HERE,check=True)
    folder,cache = HERE/'r1',DATA/'g006/r1'
    if folder.exists() or cache.exists() or shutil.disk_usage(ROOT).free<512*1024**2:
        raise ValueError('directory/space')
    folder.mkdir()
    cache.mkdir(parents=True)
    frames = results(*read(),cache)
    control = pd.read_csv(DOC/'krug_501/REZ.csv')
    bound = control.query('period=="T2019" and h==22 and pravilo=="LB501_POOL"').m17.item()
    computed = frames['groups'].query('axis=="half"').H.sum()
    np.testing.assert_allclose(computed,bound,rtol=0.,atol=1e-12)
    emit(frames,cache,folder)
    print('R1 501 reproduced; 1053 repeated inputs, no forecasts')
    print(frames['registry'].to_string(index=False))


if __name__=='__main__':
    main()
