"""Outer certificates for all geometric portfolios of the locked 350 plus the parent."""
import os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .bank import HERE,N,read,ref,io,score,source
from . import issue,screen,verify_hull

TRAIN=None


def certificate(Z,r,w,limit):
    # The tangent is valid at every iterate. Early exit once either side is decisive.
    log_r=np.log(r)
    x=np.zeros_like(r)
    low=-np.inf
    high=np.inf
    for step in range(65):
        value=r*np.exp(-x)
        loss=np.dot(w,value-1.-log_r+x)
        grad=w*(1.-value)
        products=np.einsum('ij,j->i',Z,grad)
        k=products.argmin()
        cut=loss+products[k]-np.dot(grad,x)
        if cut>low:
            low=cut
            witness=x.copy()
        high=min(loss,high)
        if low>limit+1e-10 or high<limit-1e-10 or high-low<1e-10 or step==64:
            break
        direction=Z[k]-x
        left,right=0.,1.
        for _ in range(24):
            mid=(left+right)*.5
            g=np.dot(w*direction,1.-value*np.exp(-mid*direction))
            if g>0:
                right=mid
            else:
                left=mid
        x=x+direction*((left+right)*.5)
    alt=verify_hull.lower(Z,r,w,witness)
    assert abs(low-alt)<1e-11 and low<=high+1e-12
    return min(low,alt)-limit,high-limit,abs(low-alt),step


def init(cache):
    global TRAIN
    issue.init(cache)
    TRAIN=[]
    for i in range(1,8):
        folder=HERE/f'results{i}'
        rc=read(folder/'RECEIPT.json')
        for s in ('LOCK.json','TRAIN.json','INTENT.json'):
            assert ref.digest(folder/s)==rc['outputs'][s]
        cards=HERE/f'cards{i}.csv'
        assert ref.digest(cards)==read(folder/'INTENT.json')['code'][cards.name]
        TRAIN.append((pd.read_csv(cards).values.tolist(),read(folder/'TRAIN.json'),read(folder/'LOCK.json')))
    screen.DATA=issue.DB,score.controls(source.OLD)[0]


def run_block(key):
    tag,period,h0=key.split('_')
    h=int(h0)
    x=issue.DATA[key]
    base=x['J'] if h==22 else x['K']
    shifts=[np.zeros_like(base)]
    refdata=issue.DB[key]
    y=refdata['y']
    for cards,train,locks in TRAIN:
        assert io.values_hash(y)==locks[key]['labels']
        for n,g,j,f in cards:
            a,z,state=issue.get_modules(g)[0].design(x,h,j,f)
            coef=np.asarray(train[key][str(n)]['coef'])
            pred=a*np.exp(z*coef[4+17*state+np.arange(17)])
            assert io.values_hash(pred)==locks[key]['forecasts'][str(n)]
            shifts.append(np.log(pred/base))
    assert len(shifts)==351
    Z=np.stack(shifts)
    w,names,bench,valid,prices=screen.reference(refdata)
    rmse,mae=np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]
    lower=base*np.exp(Z.min(axis=0))
    upper=base*np.exp(Z.max(axis=0))
    _,cheap=score.metrics(y,np.clip(y,lower,upper))
    ok_scale=int(cheap['rmse']<=rmse+1e-13 and cheap['mae']<=mae+1e-13)
    r=y/base
    lo,hi,error,steps=certificate(Z[:,valid],r[valid],w[valid],bench)
    def row(ticker,l,u,e,n):
        return dict(branch=tag,block=period,h=h,ticker=ticker,bound=l,upper=u,
                    possible=int(l<=1e-10),error=e,steps=n,scale=ok_scale if ticker=='M17' else -1)
    rows=[row('M17',lo,hi,error,steps)]
    for i,name in enumerate(score.NAMES):
        t=valid[:,i]
        l,u,e,n=certificate(Z[:,t,i],r[t,i],17*w[t,i],17*names[i])
        rows.append(row(name,l,u,e,n))
    return rows


def run(write):
    for name in ('HULL.md','verify_hull.py','hull.py','results7/RECEIPT.json'):
        ref.frozen(HERE/name)
    with ProcessPoolExecutor(5,initializer=init,initargs=(os.environ['GIBRID_CACHE'],)) as pool:
        items=pool.map(run_block,sorted(read(HERE/'SEAL.json')))
        t=pd.DataFrame([entry for block in items for entry in block])
    assert len(t)==54*18 and t.error.max()<1e-11
    screen.save(HERE/'hull.csv',t,write)
    a=t[t.ticker=='M17'].copy()
    a['could']=a.possible*a.scale
    print(a[a.block.str.contains('Q')].groupby(['branch','h'])[['possible','could']].sum())
    print(a[~a.block.str.contains('Q')][['branch','block','h','bound','upper','could']])
    print(t[(t.ticker!='M17')&~t.block.str.contains('Q')].groupby(['branch','h']).possible.sum())
    print('MAX DUAL ERROR',t.error.max())


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
