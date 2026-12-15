"""K694. Match three archived vintages after the target session."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from . import cache621
from .queue687 import H,blocks,calendar,sufficient

DIR=ROOT/'early_691'


def match(s,vt):
    ok=~np.isnat(vt)
    dates=np.unique(vt[ok])
    source_idx=np.full((len(dates),17,3),-1,dtype='<i8')
    j,i,k=np.nonzero(ok)
    places=np.searchsorted(dates,vt[ok])
    if len(set(zip(places,i,k)))!=len(j):
        raise ValueError('duplicate label')
    source_idx[places,i,k]=j
    keep=(source_idx>=0).all((1,2))
    idx=source_idx[keep]
    v=dates[keep]
    origins=s[idx]
    if (origins[:,:,0]>=v[:,None]).any() or (np.diff(idx,axis=2)>=0).any():
        raise ValueError('order')
    assert (vt[idx,np.arange(17)[:,None],np.arange(3)]==v[:,None,None]).all()
    complete=s[ok.all((1,2))]
    recent=(origins[...,0].max(1)>complete[-1]).sum() if len(complete) else len(v)
    def q(t):
        return t.astype('datetime64[M]').astype(int)//3
    summary=dict(issued=len(s),unique=len(dates),complete=len(v),first=str(v[0]) if len(v) else '',
                 last=str(v[-1]) if len(v) else '',mixed=(origins!=origins[:,:1]).any((1,2)).sum(),
                 cross=(q(origins)!=q(v[:,None,None])).any((1,2)).sum(),recent=recent,
                 sha=sha256(idx.tobytes()).hexdigest(),active=int(len(v)>=22))
    return v,idx,summary


def aligned(idx,rv,xp):
    if (xp<=0).any() or not np.isfinite(xp).all() or xp.shape!=rv.shape:
        raise ValueError('price')
    ind=idx,np.arange(17)[:,None],np.arange(3)
    y=rv[ind]
    if not (y==y[:,:,:1]).all() or (y<0).any():
        raise ValueError('settlement')
    return np.concatenate([xp[ind],y[:,:,:1]],axis=2)


def ratio(num,den):
    return num/den if den>0 else None


def contrast(x,y):
    # Direct residual sums avoid cancellation on removing the only shock.
    xy=x*y
    a,b,c=(np.mean(z,axis=1) for z in (x*x,y*y,xy))
    xx,yy,m=a.mean(),b.mean(),c.mean()
    norms=np.sqrt(a.sum())*np.sqrt(b.sum())
    cos=ratio(c.sum(),norms)
    def without(z):
        return np.r_[0.,np.cumsum(z[:-1])]+np.r_[np.cumsum(z[:0:-1])[::-1],0.]
    norm=np.sqrt(without(a))*np.sqrt(without(b))
    keep=norm>0.
    drop=list(without(c)[keep]/norm[keep])
    assert all(abs(item)<=1+1.e-9 for item in drop+[cos] if item is not None)
    return dict(xx=xx,yy=yy,xy=m,cos=cos,pos=(xy>0).mean(),neg=(xy<0).mean(),
                peak=ratio(abs(c).max(),abs(c).sum()),lo=min(drop,default=None),hi=max(drop,default=None))


def peer(x):
    return (x.sum(1,keepdims=True)-x)/16.


def diagnose(key,raw,names,out):
    first,five,old,y=raw.transpose(2,0,1)
    l,n,e,r=(five-old)/old,(first-five)/old,(y-first)/old,y/old-1.
    np.testing.assert_allclose(l+n+e,r,rtol=1.e-9,atol=1.e-9)
    energy={k:(x*x).mean() for k,x in zip('LNER',(l,n,e,r))}
    cross=dict(LN=2*(l*n).mean(),LE=2*(l*e).mean(),NE=2*(n*e).mean())
    np.testing.assert_allclose(sum(cross.values())+sum(energy[k] for k in 'LNE'),energy['R'],
                               rtol=1.e-9,atol=1.e-9)
    shares={'common'+k:ratio((x.mean(1)**2).mean(),energy[k]) for k,x in zip('LNE',(l,n,e))}
    assert all(0<=a<=1.+1.e-9 for a in shares.values() if a is not None)
    out['energy'].append(dict(**key,**energy,**cross,**shares))
    for k,x,z in [('S',peer(e),e),('V',l,n),('A',peer(l+n),e)]:
        row=contrast(x,z)
        if k=='S' and energy['E']>0:
            np.testing.assert_allclose(row['xy']/energy['E'],(17*shares['commonE']-1)/16.,atol=1.e-9)
        out['pairs'].append(dict(**key,channel=k,ticker='all',**row))
        for i,name in enumerate(names):
            out['pairs'].append(dict(**key,channel=k,ticker=name,**contrast(x[:,i:i+1],z[:,i:i+1])))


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
        v,idx,meta=match(s,vt)
        v1,idx1,meta1=match(s,tv)
        assert meta1==meta
        np.testing.assert_array_equal(idx,idx1)
        key=dict(branch=tag,block=str(b))
        out['support'].append(dict(**key,**meta))
        if release:
            np.testing.assert_array_equal(rv,second)
            xp=np.concatenate(current) if current else np.empty((0,17,3))
            raw=aligned(idx,rv,xp)
            if last:
                v0,idx0,raw0=last
                np.testing.assert_array_equal(v[:len(v0)],v0)
                np.testing.assert_array_equal(idx[:len(v0)],idx0)
                np.testing.assert_array_equal(raw[:len(v0)],raw0)
            last=v,idx,raw
            if len(v):
                diagnose(dict(**key,segment='all',n=len(v)),raw,names,out)
                if str(b)==str(yr):
                    for y in range(2015,yr):
                        rows=raw[v.astype('datetime64[Y]').astype(int)+1970==y]
                        if len(rows):
                            diagnose(dict(**key,segment=str(y),n=len(rows)),rows,names,out)
            if str(b)!=str(yr):
                current.append(np.stack([archive[tag,h,str(b)]['XP'] for h in H],axis=2))


def build(release):
    out={k:[] for k in ['support','energy','pairs']}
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


def run(check,release):
    guard(690,check,691)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue691.py'],check=True)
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
