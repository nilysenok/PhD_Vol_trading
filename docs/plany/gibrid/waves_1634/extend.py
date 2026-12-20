"""Re-test exclusions after adding another complete family. Positive old witnesses remain feasible."""
import os,sys
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from . import issue,screen,common,hull,joint,scale,order,ordinal,verify_order
from .bank import HERE,read,ref,io


def setup():
    hull.init(os.environ['GIBRID_CACHE'])
    folder=HERE/'results8'
    rc=read(folder/'RECEIPT.json')
    for s in ('LOCK.json','TRAIN.json','INTENT.json'):
        assert ref.digest(folder/s)==rc['outputs'][s]
    cards=HERE/'cards8.csv'
    assert ref.digest(cards)==read(folder/'INTENT.json')['code'][cards.name]
    hull.TRAIN.append((pd.read_csv(cards).values.tolist(),read(folder/'TRAIN.json'),read(folder/'LOCK.json')))


def year(key):
    x=issue.DATA[key]
    h=int(key.split('_')[-1])
    a=x['J'] if h==22 else x['K']
    y=issue.DB[key]['y']
    w,lim,bench,valid,_=screen.reference(issue.DB[key])
    Z=[np.zeros_like(a)]
    for cards,train,locks in hull.TRAIN:
        for n,g,j,f in cards:
            b,z,s=issue.get_modules(g)[0].design(x,h,j,f)
            pred=b*np.exp(z*np.asarray(train[key][str(n)]['coef'])[4+17*s+np.arange(17)])
            assert io.values_hash(pred)==locks[key]['forecasts'][str(n)]
            Z.append(np.log(pred/a))
    Z=np.stack(Z)
    assert len(Z)==401
    lo,hi,error,steps=hull.certificate(Z[:,valid],y[valid]/a[valid],w[valid],bench)
    ans=joint.certify(Z,np.where(valid,y,0.)/a,17*w,17*lim,bench,key)
    return dict(**ans,lower=lo,upper=hi)


def incompatible(packs,keys):
    m=np.eye(1,401)[0]
    rows=[]
    for step in range(32):
        current=[common.bound(packs[key],m) for key in keys]
        if max(float(v.max()) for _,v in current)<-1e-9:
            return 1,0.
        rows.extend(a for a,_ in current)
        mat=np.concatenate(rows)
        # Dual form of the minimax LP. Verify the mixture of planes on all 401 vertices.
        n=len(mat)
        ans=linprog(np.r_[np.zeros(n),-1.],A_ub=np.c_[-mat.T,np.ones(401)],b_ub=np.zeros(401),
                    A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)],
                    method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert ans.success
        weights=np.maximum(ans.x[:-1],0.)
        weights/=weights.sum()
        margin=np.einsum('i,ij->j',weights,mat).min()
        if margin>1e-8:
            return -1,float(margin)
        m=np.maximum(-ans.ineqlin.marginals,0.)
        m/=m.sum()
    return 0,0.


def run(write):
    for name in ('EXTEND.md','extend.py','results8/RECEIPT.json','ordinal.py','refined.csv','scale.csv',
                 'joint.csv','verify_order.py','regime_groups.csv','refined_order.csv','ordinal.csv'):
        ref.frozen(HERE/name)
    setup()
    # Existing successful years and quarters cannot become impossible by enlarging the simplex.
    base=pd.read_csv(HERE/'joint.csv')
    years=[year(k) for k in base.loc[base.excluded==1,'block']]
    assert len(years)==3
    keys,old=order.feasibility()
    for rec in pd.read_csv(HERE/'refined.csv').itertuples():
        old[tuple(rec.quarters.split())]=rec.status
    q=pd.read_csv(HERE/'scale.csv')
    result=[]
    for key in q.loc[q.status==-1,'block']:
        z,y,a,limits=common.get(key)
        status,margin,upper,steps=scale.search(z,y,a,limits)
        result.append(dict(block=key,status=status,margin=margin,upper=upper,steps=steps))
    print('quarter status',result,flush=True)
    screen.save(HERE/'extended_year.csv',pd.DataFrame(years),write)
    screen.save(HERE/'extended_quarter.csv',pd.DataFrame(result),write)
    if any(v['status']!=-1 for v in result):
        print('Re-evaluate the necessary quarters before referring to sets')
        return
    packs={k:common.get(k) for k in keys}
    statuses={}
    tested=[]
    for n in range(1,9):
        for subset in combinations(keys,n):
            if old[subset]==1:
                statuses[subset]=1
            elif any(statuses.get(g)==-1 for g in combinations(subset,n-1)):
                statuses[subset]=-1
            else:
                status,margin=incompatible(packs,subset)
                statuses[subset]=status
                tested.append(dict(quarters=' '.join(subset),status=status,margin=margin))
    print('sets',pd.Series(list(statuses.values())).value_counts().to_dict(),flush=True)
    screen.save(HERE/'extended_sets.csv',pd.DataFrame(tested),write)
    assert len(statuses)==255
    left=0
    for i in range(1,8):
        for g in combinations(keys,i):
            rest=tuple(k for k in keys if k not in g)
            left+=int(min(statuses[g],statuses[rest])>=0)
    print('two portfolios',left//2)
    assert left%2==0
    db=issue.DB
    states=ordinal.assign(db,keys,statuses)
    print('rank assignments',states.status.value_counts().to_dict())
    screen.save(HERE/'extended_ordinal.csv',states,write)
    lookup=[0]*256
    for k,v in statuses.items():
        lookup[sum(verify_order._BITS[s] for s in k)]=v
    series={k:order.columns(db[k],False) for k in keys}
    out=[]
    for col in series[keys[0]]:
        vals={k:series[k][col] for k in keys}
        low,high=[order.need(vals,statuses,i) for i in (0,1)]
        assert (low,high)==verify_order._enumerate(sorted(keys,key=vals.get),vals,lookup)
        out.append(dict(source=col[0],score=col[1],lower=low,upper=high))
    reduced=pd.DataFrame(out)
    print('three intervals',len(reduced[reduced.lower<=3]),len(reduced[reduced.upper<=3]))
    screen.save(HERE/'extended_order.csv',reduced,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
