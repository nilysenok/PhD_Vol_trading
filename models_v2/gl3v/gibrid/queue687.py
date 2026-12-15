"""К690. Three complete graph contrasts. No forecast evaluation."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from . import cache621
from .screen686 import blocks

DIR=ROOT/'early_687'
H=(1,5,22)
SPECTRA={'S':(17/16,0,17/16),'V':(0,3/2,3/2),
         'A':(17/16,3/2,31/32),'K':(51/50,)*3}


def operators():
    i,h=np.indices((17,3)).reshape(2,51)
    x,y=i[:,None]!=i,h[:,None]!=h
    result={}
    for name,p in [('S',x&~y),('V',~x&y),('A',x&y),('K',x|y)]:
        degree=dict(S=16,V=2,A=32,K=50)[name]
        assert np.all(p.sum(1)==degree) and np.array_equal(p,p.T) and not p.diagonal().any()
        result[name]=np.eye(51)-p/degree
    np.testing.assert_allclose(16*result['S']+2*result['V']+32*result['A'],50*result['K'])
    return result


def features(xp,t):
    if xp.shape!=t.shape or xp.shape[1:]!=(17,3) or not np.isfinite([xp,t]).all():
        raise ValueError('archive')
    if (xp<=0).any() or (t<=0).any():
        raise ValueError('price')
    x=np.tanh(np.log(t/xp))
    z=x-x.mean(1,keepdims=True)
    u=np.tanh(np.log(xp[:,:,2]/xp[:,:,0]))
    return np.stack((np.ones_like(x),x,z,np.broadcast_to(u[:,:,None],x.shape)),axis=-1)


def calendar(panel,names,s,cut,release):
    # No numerical RV access in phase one.
    if (s>=cut).any() or (s[1:]<=s[:-1]).any():
        raise ValueError('origin')
    vt=np.full((len(s),17,3),np.datetime64('NaT','D'))
    rv=np.full(vt.shape,np.nan) if release else None
    for i,name in enumerate(names):
        one=panel.loc[panel.ticker.eq(name)&(panel.date<pd.Timestamp(cut))]
        d=one.date.to_numpy('datetime64[D]')
        if (d[1:]<=d[:-1]).any():
            raise ValueError('order')
        if not len(d):
            continue
        a=d.searchsorted(s)
        own=d[np.minimum(len(d)-1,a)]==s
        for k,h in enumerate(H):
            ok=own&(a+h<len(d))
            values=a[ok]+h
            ix=np.flatnonzero(ok)
            if name=='IRAO':
                keep=d[values]!=np.datetime64('2015-01-20')
                ix,values=ix[keep],values[keep]
            vt[ix,i,k]=d[values]
            if release:
                rv[ix,i,k]=one.rv.to_numpy(float)[values]
    valid=~np.isnat(vt)
    if (vt>=cut).any() or (vt<=s[:,None,None]).any():
        raise ValueError('maturity')
    if release and (not np.array_equal(np.isfinite(rv),valid) or (rv<0.).any()):
        raise ValueError('outcome')
    return vt,rv


def decompose(r):
    a=r.mean((1,2),keepdims=True)
    b=r.mean(2,keepdims=True)-a
    c=r.mean(1,keepdims=True)-a
    d=r-a-b-c
    parts=np.stack(np.broadcast_arrays(a,b,c,d),axis=-1).reshape(len(r),51,4)
    gram=np.einsum('nia,nib->nab',parts,parts,optimize=False)
    np.testing.assert_allclose(gram*(1.-np.eye(4)),0.,atol=1.e-9)
    return parts


def norm(a):
    return np.sqrt(np.square(a).sum())


def angle(a,b):
    x,y=norm(a),norm(b)
    return (a*b).sum()/x/y if min(x,y)>1.e-12 else None


def geometry(key,r,w,names,out):
    parts=decompose(r)
    w=w.reshape(len(r),51,4)
    gs={}
    reports=[]
    for k,L in operators().items():
        value=np.einsum('si,ij->sj',r.reshape(-1,51),L,optimize=False)
        mapped=parts[:,:,1:]*np.array(SPECTRA[k])
        np.testing.assert_allclose(value,mapped.sum(2),atol=1.e-9,rtol=1.e-9)
        energies=(mapped**2).mean((0,1))
        total=(value**2).mean(1)
        np.testing.assert_allclose(energies.sum(),total.mean(),atol=1.e-9,rtol=1.e-9)
        peak=total.max()/total.sum() if norm(value)>1.e-12 else None
        spread=np.einsum('ij,sjk->sik',L,w,optimize=False)
        if k=='S':
            np.testing.assert_allclose(spread[:,:,1],spread[:,:,2],atol=1.e-9)
        if k=='V':
            np.testing.assert_allclose(spread[:,:,3],0.,atol=1.e-9)
        g=(value[:,:,None]*w).mean(0)
        gs[k]=g
        reports.append(dict(**key,channel=k,energy=total.mean(),
            identity=energies[0],term=energies[1],interaction=energies[2],peak=peak,
            **dict(zip(('w0','wx','wz','wu'),(spread**2).mean((0,1)))),norm=norm(g)))
        for j,row in enumerate(g):
            out['gradient'].append(dict(**key,channel=k,ticker=names[j//3],h=H[j%3],
                **dict(zip(('g0','gx','gz','gu'),row))))
    for row in reports:
        row.update({'cos'+v:angle(gs[row['channel']],gs[v]) for v in 'KSVA'})
        out['geometry'].append(row)


def branch(tag,yr,panel,archive,release,out):
    names=sorted(panel.ticker.unique())
    assert len(names)==17
    years=panel.date.to_numpy('datetime64[D]')
    dates=np.unique(years[years>=np.datetime64('2015-01-01')])
    current=[]
    last=None
    for b in blocks(yr):
        cut=np.datetime64(b.start_time,'D')
        s=dates[dates<cut]
        vt,rv=calendar(panel,names,s,cut,release)
        before=panel.loc[panel.date<pd.Timestamp(cut)].copy()
        tv,second=calendar(before,names,s,cut,release)
        np.testing.assert_array_equal(tv,vt)
        if release:
            np.testing.assert_array_equal(rv,second)
        xp,t=(np.concatenate([a[k] for a in current]) if current else np.empty((0,17,3)) for k in (0,1))
        w=features(xp,t)
        if len(xp)!=len(s):
            raise ValueError('version')
        if last is not None:
            v0,w0,r0=last
            n=len(v0)
            use=~np.isnat(v0)
            np.testing.assert_array_equal(vt[:n][use],v0[use])
            np.testing.assert_array_equal(w[:n],w0)
            if release:
                np.testing.assert_array_equal(rv[:n][use],r0[use])
        last=vt,w,rv
        good=~np.isnat(vt)
        keep=good.all((1,2))
        ready=s[keep]
        spread=np.ptp(w[keep,...,1:],axis=0).min((0,1)) if len(ready) else np.zeros(3)
        mixed=(vt[keep]!=vt[keep,:1]).any((1,2)).sum()
        key=dict(branch=tag,block=str(b))
        out['support'].append(dict(**key,issued=len(s),**dict(zip(('h1','h5','h22'),good.sum((0,1)))),
            complete=len(ready),first=str(ready[0]) if len(ready) else '',
            last=str(ready[-1]) if len(ready) else '',mixed=mixed,
            minx=spread[0],minz=spread[1],minu=spread[2],active=int(len(ready)>=22 and spread.min()>1.e-12)))
        if release and len(ready):
            geometry(key,rv[keep]/xp[keep],w[keep],names,out)
        if str(b)!=str(yr):
            current.append(tuple(np.stack([archive[tag,h,str(b)][name] for h in H],axis=2)
                                 for name in ('XP','T')))


def build(release):
    out={k:[] for k in ['support','geometry','gradient']}
    for tag,yr in cache621.ENDS.items():
        frame=source(f'{yr}-12-31')
        data,_=cache621.load(tag)
        branch(tag,yr,frame if release else frame[['date','ticker']],data,release,out)
    for k,rows in out.items():
        if not rows:
            continue
        a=pd.DataFrame(rows)
        same=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same)==2*len(same.drop_duplicates())
    return out


def sufficient(rows):
    for tag,yr in cache621.ENDS.items():
        v=[r['active'] for r in rows if r['branch']==tag]
        if len(v)!=len(blocks(yr)) or not v[-1] or sum(v[:-1])*4<3*(len(v)-1):
            return False
    return True


def run(check,release):
    guard(687,check,687)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue687.py'],check=True)
    DIR.mkdir(exist_ok=True)
    for phase in ([False,True] if release else [False]):
        out=build(phase)
        for k,rows in out.items():
            if not rows:
                continue
            path=DIR/(k+'.csv')
            payload=pd.DataFrame(rows).to_csv(index=False).encode()
            if check or release and k=='support':
                if path.read_bytes()!=payload:
                    raise ValueError(k)
            else:
                with path.open('xb') as f:
                    f.write(payload)
            print(k,len(rows),sha256(payload).hexdigest())
        if not sufficient(out['support']):
            if release:
                raise ValueError('unsupported')
            print('STOP before ratios')
        elif not release:
            print('await both support checks')


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
