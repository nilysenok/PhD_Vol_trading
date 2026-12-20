"""Can the same vector pass both year and necessary quarters in its assigned state?"""
from itertools import combinations
import os,sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from .bank import HERE,N,ref
from . import extend,common,order,screen,issue,joint,verify_joint


def labels(tag):
    past=[]
    result={}
    for key in sorted(k for k in issue.DB if k.startswith(tag+'_') and k.endswith('_22')):
        x=issue.DATA[key]
        a=np.round(np.median(np.log(x['V'][N.index('DYN842_J')]/x['J']),axis=1),8)
        b=np.round(np.sort(np.log(x['V'][24])-np.log(x['J2']),axis=1)[:,8],8)
        np.testing.assert_array_equal(a,b)
        if past:
            assert len(past)>=22
            t=np.asarray(past[-22:])
            s=(t<a[0]).sum()*2+(t==a[0]).sum()
            grade=int(3*s>44)+int(3*s>88)
            assert grade==int(np.searchsorted([44,88],3*s,side='left'))
            result[key]=grade
        if 'Q' in key:
            past.extend(b)
    return result


def strengthen(packs,keys,year):
    z,y,a,_=packs[year]
    w,lim,bench,valid,_=screen.reference(issue.DB[year])
    r=np.where(valid,y,0.)/a
    choices=list(combinations(range(17),9))
    allowed=np.ones(len(choices),dtype=bool)
    masks=np.zeros((len(choices),17),dtype=bool)
    masks[np.arange(len(choices))[:,None],np.array(choices)]=True
    exclusions=[]
    weights=np.eye(1,len(z))[0]
    history=[]
    reserve=[]
    def add(m):
        all_rows,actual=zip(*(common.bound(packs[key],m) for key in keys))
        shift=np.einsum('i,ijk->jk',m,z)
        rows,loss=joint.cuts(z,r,17*w,17*lim,shift)
        alt=verify_joint.cuts(z,r,17*w,17*lim,shift)
        assert np.max(abs(rows-alt))<1e-11
        history.append(np.vstack([np.minimum(rows,alt)/((17*lim)[:,None]),*all_rows]))
        return loss,np.concatenate(actual)
    add(weights)
    for it in range(512):
        if not allowed.any() or len(history)>=28:
            break
        chosen=np.asarray(choices[np.argmax(allowed)])
        need=np.r_[chosen,np.arange(17,len(history[0]))]
        mat=np.array(history)[:,need,:].reshape(-1,len(z))
        n=len(mat)
        ans=linprog(np.r_[np.zeros(n),-1.],A_ub=np.c_[-mat.T,np.ones(len(z))],b_ub=np.zeros(len(z)),
            A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)],
            method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert ans.success
        mix=ans.x[:-1].clip(min=0.)
        mix/=mix.sum()
        margin=np.einsum('i,ij->j',mix,mat).min()
        if margin>1e-8:
            active=need[mix.reshape(len(history),-1).sum(0)>0]
            subset=active[active<17].tolist()
            allowed&=~masks[:,subset].all(1)
            exclusions.append(set(subset))
            reserve.append(margin)
        else:
            m=(-ans.ineqlin.marginals).clip(min=0.)
            m/=m.sum()
            loss,actual=add(m)
            if actual.max()<-1e-9 and (loss< -1e-10).sum()>=9:
                assert verify_joint.count9(exclusions)==int(allowed.sum())
                return 1,len(exclusions),int(allowed.sum()),0.
    assert verify_joint.count9(exclusions)==int(allowed.sum())
    return -int(not allowed.any()),len(exclusions),int(allowed.sum()),min(reserve,default=0.)


def run(write):
    for name in ('BIND.md','bind.py','extend.py','extended_ordinal.csv','extended_year.csv','common.py','joint.py'):
        ref.frozen(HERE/name)
    extend.setup()
    passed=pd.read_csv(HERE/'extended_ordinal.csv')
    assert passed[passed.status>=0][['source','method']].values.tolist()==[['DYN842_J','recent22']]
    required=order.feasibility()[0]
    out=[]
    for tag in ('full','T2019'):
        states=labels(tag)
        year,=[k for k in states if 'Q' not in k]
        keys=[k for k,c in states.items() if c==states[year] and
              ('Q' not in k or k.replace('full_','T2019_') in required)]
        packs={k:common.get(k) for k in keys}
        status,margin=extend.incompatible(packs,keys)
        response=strengthen(packs,keys,year) if status>=0 else (-1,1,0,margin)
        out.append(dict(year=year,state=states[year],keys=' '.join(keys),scale_status=status,
                    status=response[0],conflicts=response[1],remaining=response[2],reserve=response[3]))
        print(out[-1],flush=True)
    screen.save(HERE/'bind.csv',pd.DataFrame(out),write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
