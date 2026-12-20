"""Sharp lower bound on losses for every row-wise interpolation of nine frozen forecasts."""
import json
import sys
import numpy as np
import pandas as pd
from . import issue,third,fifth,sixth,sync
from .runner import HERE,ref,io,require
from .audit import audit

SELECT=[1281,1341,1371,1381,1391,1401,1411,1421,1431]


def assemble():
    for path in ('hull.py','HULL.md'):
        ref.frozen(HERE/path)
    for n in (3,5,6):
        audit(n)
    bank,coverage=sync.material()
    assert coverage==json.loads((HERE/'SUPPORT.json').read_text())
    packets,locks,details,entries=third.release()
    def read(w,name):
        return json.loads((HERE/f'results{w}/{name}.json').read_text())
    assert details==read(3,'TRAIN') and locks==read(3,'LOCK')
    state=[(n,read(n,'TRAIN'),read(n,'LOCK')) for n in (5,6)]
    result={}
    for key in packets:
        if not key.endswith('_22'):
            continue
        tag,date,_=key.split('_')
        trio=[f'{tag}_{date}_{h}' for h in issue.H]
        K=np.stack([packets[name][3][40:] for name in trio],axis=1)
        _,keys,s,y,v,_=entries[key]
        live,_=fifth.support(keys,s.astype(int))
        C,_,_=sixth.past(bank[tag],s.astype(int))
        group=[K[7,2]]
        expected=[locks[key]['forecasts']['1281']]
        for w,train,old in state:
            c=np.asarray(train[key]['coef'])
            z,u=fifth.features(K,live) if w==5 else sixth.features(C)
            shift=c[:,0,None,None]*z+c[:,1,None,None]*u
            array=np.tile(K[:,2],(5,1,1))*np.exp(shift)
            for i,a in enumerate(array):
                num=1134+(w-1)*50+i
                if num in SELECT:
                    group.append(a)
                    expected.append(old[key]['forecasts'][str(num)])
            require(io.values_hash(y)==old[key]['labels']==locks[key]['labels'],'LABELS')
        require([io.values_hash(a) for a in group]==expected and len(group)==9,'FORECASTS')
        result[key]=(np.stack(group),y,expected)
    require(len(result)==18,'18')
    return result


def lower(a,y):
    # Evaluate unavoidable loss outside the interval without issuing a new forecast.
    mask=y>0
    mass=mask/(mask.sum(0)*17)
    q=lambda x:x-1-np.log(x)
    high,low=a.max(0),a.min(0)
    under=(y>high)&mask
    over=(y<low)&mask
    left=np.sum(mass[over]*q(y[over]/low[over]))
    right=np.sum(mass[under]*q(y[under]/high[under]))
    # By name, use endpoint losses and the crossing of log ratios.
    obj=[]
    for i in range(17):
        take=mask[:,i]
        x=np.log(a[:,take,i]/y[take,i])
        endpoint=np.min(np.expm1(-x)+x,axis=0)
        union=(x.min(0)<=0)&(x.max(0)>=0)
        obj.append(np.where(union,0.,endpoint).mean())
    require(abs(np.mean(obj)-left-right)<1e-11,'LOWER')
    return left,right,mass[mask&~(under|over)].sum()


def main():
    toy=np.stack([np.full((5,17),price) for price in (1.,2.,3.)])
    val=np.tile(np.array([.5,2.,4.,0.,1.])[:,None],(1,17))
    x,z,m=lower(toy,val)
    np.testing.assert_allclose([x,z,m],[(-.5+np.log(2))/4,(1/3-np.log(4/3))/4,.5])
    data=assemble()
    table=pd.read_csv(HERE/'results3/ledger.csv',float_precision='round_trip')
    rows=[]
    for key,(a,y,expected) in data.items():
        branch,date,_=key.split('_')
        refrow=table.loc[(table['round']==1281)&(table.branch==branch)&(table.block==date)&(table.h==22)]
        assert len(refrow)==1
        base=refrow.iloc[0]
        left,right,support=lower(a,y)
        best=base.loss-base.gap
        gap=left+right-best
        assert gap<=base.gap+1e-12 and abs(gap)>1e-10
        assert [io.values_hash(u) for u in a]==expected
        rows.append(dict(branch=branch,block=date,h=22,control=base.best_control,best=best,below=left,above=right,
                         inside=support,lower=left+right,least_gap=gap,possible=int(gap < -1e-12)))
    p=HERE/'hull.csv'
    out=pd.DataFrame(rows).to_csv(index=False)
    if sys.argv[1:]==['--write']:
        with p.open('x') as stream:
            stream.write(out)
    assert p.read_text()==out
    print('PASS 162 locks and 18 interval bounds')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    main()
