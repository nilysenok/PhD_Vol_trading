"""Recompute both pooled and name-level relaxations on the fixed 500+parent bank."""
from concurrent.futures import ProcessPoolExecutor
import os,sys
import numpy as np
import pandas as pd
from .bank import HERE,N,read,ref,io,score,source
from . import issue,screen,extend,hull,scale,joint


def setup(cache):
    os.environ['GIBRID_CACHE']=cache
    extend.setup()
    for i in [9,10]:
        folder=HERE/f'results{i}'
        rc=read(folder/'RECEIPT.json')
        for s in ('LOCK.json','TRAIN.json','INTENT.json'):
            assert ref.digest(folder/s)==rc['outputs'][s]
        cards=HERE/f'cards{i}.csv'
        assert ref.digest(cards)==read(folder/'INTENT.json')['code'][cards.name]
        hull.TRAIN.append((pd.read_csv(cards).values.tolist(),read(folder/'TRAIN.json'),read(folder/'LOCK.json')))


def check(key):
    x=issue.DATA[key]
    h=int(key.split('_')[-1])
    a=x['J'] if h==22 else x['K']
    y=issue.DB[key]['y']
    w,lim,bench,valid,prices=screen.reference(issue.DB[key])
    logs=[np.zeros_like(a)]
    for cards,train,locks in hull.TRAIN:
        assert io.values_hash(y)==locks[key]['labels']
        for n,g,j,f in cards:
            b,z,s=issue.get_modules(g)[0].design(x,h,j,f)
            pred=b*np.exp(z*np.asarray(train[key][str(n)]['coef'])[4+17*s+np.arange(17)])
            assert io.values_hash(pred)==locks[key]['forecasts'][str(n)]
            logs.append(np.log(pred/a))
    Z=np.stack(logs)
    assert len(Z)==501
    if 'Q' in key:
        lims=np.r_[bench,np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]]
        status,margin,upper,steps=scale.search(Z,y,a,lims)
        return dict(block=key,status=status,margin=margin,upper=upper,steps=steps)
    r=np.where(valid,y,0.)/a
    ans=joint.certify(Z,r,17*w,17*lim,bench,key)
    bounds=[]
    for i in range(17):
        take=valid[:,i]
        bounds.append(hull.certificate(Z[:,take,i],r[take,i],17*w[take,i],17*lim[i])[:2])
    lo,hi=np.array(bounds).T
    return dict(**ans,personal_possible=int((lo<=1e-10).sum()),personal_proved=int((hi<-1e-10).sum()),
                personal_lower=lo.mean()+lim.sum()-bench,personal_upper=hi.mean()+lim.sum()-bench)


def run(write):
    for name in ['FINALBOUND.md','finalbound.py','scale.py','joint.py','hull.py','extend.py',
                 'results9/RECEIPT.json','results10/RECEIPT.json']:
        ref.frozen(HERE/name)
    keys=sorted(read(HERE/'results10/LOCK.json'))
    assert len(keys)==54
    with ProcessPoolExecutor(5,initializer=setup,initargs=(os.environ['GIBRID_CACHE'],)) as pool:
        rows=list(pool.map(check,keys))
    q=pd.DataFrame([r for r in rows if 'Q' in r['block']])
    a=pd.DataFrame([r for r in rows if 'Q' not in r['block']])
    assert len(q)==48 and len(a)==6
    print(a[['block','excluded','personal_possible','personal_proved','personal_lower','personal_upper']].to_string(index=False))
    print(q.groupby([q.block.str.split('_').str[0],q.block.str.split('_').str[2]]).status.value_counts())
    screen.save(HERE/'final_quarters.csv',q,write)
    screen.save(HERE/'final_years.csv',a,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
