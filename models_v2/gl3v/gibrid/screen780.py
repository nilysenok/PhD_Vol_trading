"""K783. Check moment restrictions without scoring a forecast."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from .screen777 import inputs
from . import pair591 as p,queue746 as prev,cache621,queue780 as r

DIR=ROOT/'early_780'


def branch(tag,yr,out):
    frame,names,dates,rv,issue=inputs(tag,yr)
    oldprefix=[]
    for j,h in enumerate((1,5,22),1):
        xp=issue[:,:,j]
        z=r.receipts(dates,names,rv,xp,h)
        oldprefix.append(z[dates<np.datetime64('2016-01-01')])
        code=sha256(z.tobytes()).hexdigest()
        y,v=p.labels(frame,dates,names,h)
        valid=prev.trainmask(names,y,v)
        u,i=np.where(valid)
        pos=dates.searchsorted(v[valid])
        np.testing.assert_array_equal(dates[pos],v[valid])
        np.testing.assert_array_equal(z[pos,i,0],u+1)
        np.testing.assert_array_equal(rv[pos,i],y[valid])
        assert valid.sum()==(z[:,:,0]>0).sum()
        old=[[0]*3 for _ in range(3)]
        n=0
        last=-1
        for period in blocks(yr):
            start,end=np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
            s=np.flatnonzero((dates>=start)&(dates<=end))
            assert last<s[0]
            for t in (s[0],s[-1]):
                np.testing.assert_array_equal(r.receipts(dates[:t],names,rv[:t],xp[:t],h),z[:t])
            inblock=(v[s]<=end)
            mask=valid[s]&inblock
            mis=mask&(dates.searchsorted(v[s])!=s[:,None]+h)
            a,b,c=r.eligible(z[:s[-1]+1],s,h)
            assert np.array_equal(a,s[(mask&~mis).all(axis=1)]+h)
            key=dict(branch=tag,block=str(period),h=h)
            out['clock'].append(dict(**key,count=((y[s]>0)&inblock).sum(),masked=mask.sum(),
                mismatch=mis.sum(),A=len(a),B=len(b),C=len(c),first=str(dates[c[0]]) if len(c) else '',
                last=str(dates[c[-1]]) if len(c) else '',sha256=code))
            cur=[r.sums(z,h,c,k) for k in (0,1,2,3)]
            broad=r.sums(z,h,b,1)
            for i,channel in enumerate('PQD'):
                x,y1,w,q=[l[i] for l in cur]
                stats=r.flags(channel,old[i],n,len(b),len(c),broad[i],y1,w)
                out['moment'].append(dict(**key,channel=channel,old=n,
                    old0=old[i][0],old2=old[i][1],old3=old[i][2],B=len(b),C=len(c),
                    b1=broad[i],c0=x,c1=y1,c2=w,c3=q,**stats))
                if str(period)!=str(yr):
                    old[i]=[aa+bb for aa,bb in zip(old[i],(x,w,q))]
            if str(period)!=str(yr):
                n+=len(c)
                if len(c):
                    last=c[-1]
        print(tag,h,flush=True)
    return oldprefix


def gates(table):
    for (tag,h,k),df in table.groupby(['branch','h','channel']):
        q=df.block.str.contains('Q')
        row=dict(branch=tag,h=h,channel=k)
        for name in ('support','passed','common'):
            num=df.loc[q,name].sum()
            outer=df.loc[~q,name].item()
            row.update({name+'_count':num,name+'_outer':outer,name:int(num*4>=q.sum()*3 and outer)})
        yield row


def run(check):
    guard(780,check,780)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue780.py'],check=True)
    out=dict(clock=[],moment=[])
    prefixes=[branch(tag,yr,out) for tag,yr in cache621.ENDS.items()]
    np.testing.assert_array_equal(*prefixes)
    data={k:pd.DataFrame(v) for k,v in out.items()}
    data['gate']=pd.DataFrame(gates(data['moment']))
    assert [len(x) for x in data.values()]==[54,162,18]
    DIR.mkdir(exist_ok=True)
    for k,a in data.items():
        payload=a.to_csv(index=False).encode()
        dst=DIR/(k+'.csv')
        if check:
            assert dst.read_bytes()==payload
        else:
            with dst.open('xb') as f:
                f.write(payload)
        print(k,len(a),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
