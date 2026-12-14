"""Проверка R1: прямой SVD взвешенного дизайна и перебор по строкам."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy import linalg, spatial, special, stats
from scipy.sparse.csgraph import connected_components

HERE=Path(__file__).resolve().parent
DOC=HERE.parents[2]
ROOT=DOC.parents[2]
COLS=['ticker','date','tp','rv']
BASE='H152_P22'
NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
APPROVED=False

def sha(x):
    return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()

def validate(p,F):
    assert not p[COLS].isna().any().any()
    assert not p.duplicated(['ticker','date']).any()
    assert not p.duplicated(['ticker','tp']).any()
    assert p.tp.gt(p.date).all() and p.date.dt.year.eq(2019).all()
    assert p.state.isin(range(8)).all()
    assert np.isfinite(p.rv).all() and p.rv.gt(0).all()
    assert len(p)==len(F) and np.isfinite(F).all() and (F>0).all()

def read():
    assert APPROVED and __debug__
    import subprocess
    assert ROOT.name=="PhD_Vol_trading_gl3v_gibrid"
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT)
    assert git('branch','--show-current').strip()==b'gl3-v-gibrid'
    for f in ['R1.md','R1_FILES.md']:
        path=DOC/'g006/reserve'/f
        assert path.read_bytes()==git('show','28c8f8182:'+str(path.relative_to(ROOT)))
    directory=ROOT/'data/regen/gl3v_gibrid'
    def path(n,name):
        return directory/f'krug_{n}'/f'{name}_T2019_h22.parquet'
    p=pd.read_parquet(path(152,BASE),columns=COLS+[BASE,'state'])
    assert sorted(p.ticker.unique())==NAMES and len(p)==4284
    meta=pd.read_csv(DOC/'g006/reserve/inventory.csv').sort_values(['n','pravilo'])
    assert len(meta)==1053 and meta.pravilo.is_unique and meta.family.nunique()==117
    data={}
    for n in range(150,501):
        for k in (5,22,63):
            name=f'H{n}_P{k}'
            q=pd.read_parquet(path(n,name),columns=COLS+[name])
            pd.testing.assert_frame_equal(p[COLS],q[COLS],check_exact=True)
            data[name]=q[name].to_numpy(dtype='<f8')
    assert set(meta.pravilo)==set(data)
    idx=p.reset_index(drop=True).sort_values(COLS[:3]).index
    sorted_data={name:v[idx] for name,v in data.items()}
    ordered=hashlib.sha256()
    for name,v in sorted_data.items():
        ordered.update(name.encode()+b'\0'+v.astype('<f8',copy=False).tobytes())
    old=pd.read_csv(DOC/'proverka/BOUND501_INPUT_AUDIT.csv').query("h==22 and period=='T2019'").iloc[0]
    assert ordered.hexdigest()==old.sha256_procedure_chain
    assert hashlib.sha256(pd.util.hash_pandas_object(p.iloc[idx][COLS],index=False).to_numpy().tobytes()).hexdigest()==old.sha256_keys
    assert np.array_equal(data[BASE],p[BASE])
    F=np.column_stack([sorted_data[name] for name in meta.pravilo])
    p=p.iloc[idx].reset_index(drop=True)
    validate(p,F)
    return p,F,meta.reset_index(drop=True)

def equiv(F,X):
    groups={}
    for j in range(F.shape[1]):
        group=groups.setdefault(sha(F[:,j]),[])
        if group:
            assert np.array_equal(F[:,j],F[:,group[0]])
        group.append(j)
    # Отсечь заведомо далёкие пары по подмножеству координат.
    candidates=spatial.cKDTree(X[::max(1,len(X)//12)].T).query_pairs(1e-10,p=np.inf)
    near={(i,j) for i,j in candidates if np.max(np.abs(X[:,i]-X[:,j]))<=1e-10}
    return groups,near

def design(a,w):
    constant=(a==a[0]).all(axis=0)
    y=a-a[0]
    y-=np.einsum('i,ij->j',w,y)
    y*=np.sqrt(w)[:,None]
    norm=np.sqrt(np.einsum('ij,ij->j',y,y))
    assert np.array_equal(norm==0,constant)
    return y,y[:,~constant]/norm[~constant],constant

def spectral(y,basis=False):
    if not y.size or not np.any(y):
        return np.zeros(y.shape[1]),(0.,0.,0),np.empty((y.shape[1],0))
    if basis:
        _,s,vt=linalg.svd(y,full_matrices=False)
    else:
        s=linalg.svdvals(y)
    e=np.pad(s*s,(0,y.shape[1]-len(s)))
    pr=e/e.sum()
    k=int(np.searchsorted(np.cumsum(pr),.9)+1)
    ranks=(np.exp(special.entr(pr).sum()),1/(np.sum(pr*pr)),k)
    v=vt[e[:len(s)]>=e[k-1]-1e-10*e[0]].T if basis else None
    return e,ranks,v

def gram(y):
    g=linalg.blas.dsyrk(1.,y,trans=1)
    return np.triu(g)+np.triu(g,1).T

def clusters(r):
    if not len(r):
        return []
    _,idx=connected_components(r>=.95,directed=False)
    return [tuple(np.flatnonzero(idx==j)) for j in np.unique(idx)]

def transfer(v,y):
    norm=np.square(y).sum()
    return np.square(np.einsum('ij,jk->ik',y,v,optimize=False)).sum()/norm if norm else np.nan

def weights(p):
    return (1/(p.ticker.nunique()*p.groupby('ticker').ticker.transform('size'))).to_numpy()

def family_stats(jr,delta,w):
    # Две независимые формулы: средний минимум и выигрыш из L1-разности.
    means=np.einsum('i,ij->j',w,jr)
    L1=spatial.distance.squareform(spatial.distance.pdist((jr*w[:,None]).T,'cityblock'))
    g=(L1-np.abs(means[:,None]-means))/2
    for i in range(len(means)):
        both=np.minimum(jr[:,i,None],jr)
        direct=np.minimum(means[i],means)-np.einsum('i,ij->j',w,both)
        np.testing.assert_allclose(g[i],direct,rtol=0,atol=1e-10)
    _,r,constant=design(delta,w)
    return g,gram(r),constant

def losses(p,F,family):
    y=p.rv.to_numpy()
    r=y[:,None]/F
    L=r-1.-np.log(r)
    base=y/p[BASE].to_numpy()
    b=base-1.-np.log(base)
    j=L.min(axis=1)
    lo,hi=F.min(axis=1),F.max(axis=1)
    h=j.copy()
    h[(y>=lo)&(y<=hi)]=0.
    z=y/np.clip(y,lo,hi)
    np.testing.assert_allclose(h,z-1.-np.log(z),rtol=0,atol=1e-10)
    assert np.all(j<=b+1e-10)
    D=L-b[:,None]
    masks=[family==k for k in np.unique(family)]
    jr=np.column_stack([np.minimum(b,L[:,m].min(axis=1)) for m in masks])
    dr=np.column_stack([D[:,m].mean(axis=1) for m in masks])
    fr=np.column_stack([r[:,m].mean(axis=1) for m in masks])
    np.testing.assert_allclose(jr.min(axis=1),j,rtol=0,atol=1e-10)
    return D,b,j,h,jr,dr,fr
