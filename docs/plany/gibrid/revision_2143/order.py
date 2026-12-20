"""Optimistic feasibility only. Returns no fitted mapping or parameters."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from .contrast import HERE,SOURCE,put
from . import issue,laws
from ..fundamental_2133 import extend,inputs
from ..waves_1634 import bank,screen


def q(z):
    return z-1.-np.log(z)


def floor(x,a,w):
    # Work in the quotient by exact ties.
    _,inv=np.unique(x,return_inverse=True)
    total=np.bincount(inv,w)
    a_sum=np.bincount(inv,w*a)
    stack=[]
    for i,(wt,mass) in enumerate(zip(total.tolist(),a_sum.tolist())):
        while stack and stack[-1][1]*wt>=mass*stack[-1][0]:
            old,b,_=stack.pop()
            mass+=b
            wt+=old
        stack.append((wt,mass,i+1))
    v=np.repeat([b/wt for wt,b,k in stack],np.diff([0]+[k for wt,b,k in stack]))
    assert np.min(v)>0 and (np.diff(v)>=0).all()
    # Independently solve the quadratic projection, certify the log-score optimum.
    other=isotonic_regression(a_sum/total,weights=total).x
    assert np.max(abs(v/other-1))<1.e-10
    g=np.cumsum(total-a_sum/v)
    assert g.max()<1.e-10 and abs(g[-1])<1.e-10
    assert np.max(abs(g[:-1]*np.diff(np.log(v))),initial=0.)<1.e-10
    loss=np.dot(w,q(a/v[inv]))
    via_logs=np.dot(total,np.log(other))-np.dot(w,np.log(a))
    assert abs(loss-via_logs)<1.e-10
    return loss


def calculate(d,p):
    y=d['y']
    wt,names,bench,ok,_=screen.reference(d)
    m=np.where(ok,y,1.)/p
    actual=(wt*q(m)).sum(0)
    scale=(wt*m).sum(0)*17
    fixed=actual-q(scale)/17
    assert np.max(abs(fixed-(wt*q(m/scale)).sum(0)))<1.e-12
    yield 'multiplier','individual',fixed.sum()-bench,int((fixed<=names+1.e-10).sum())
    for method,s in [('raw',np.ones_like(p)),('relative',d['V'][bank.N.index('L_J')])]:
        x,a=p/s,y/s
        pooled=floor(x[ok],a[ok],wt[ok])
        by_name=[]
        for i in range(17):
            valid=ok[:,i]
            by_name.append(floor(x[valid,i],a[valid,i],wt[valid,i]))
        small=np.array(by_name)
        assert small.sum()<=pooled+1.e-10 and pooled<=actual.sum()+1.e-10
        assert np.all(small<=fixed+1.e-10)
        width=int((small<=names+1.e-10).sum())
        yield method,'pooled',pooled-bench,width
        yield method,'individual',small.sum()-bench,width


def make_rows(db,data):
    locks=[bank.read(root/'LOCK.json') for root in (SOURCE/'result',issue.OUT)]
    screen.DATA=db,bank.score.controls(bank.source.OLD)[0]
    with np.load(SOURCE/'result/parameters.npz',allow_pickle=False) as reg:
        for key in data:
            if '2014' in key:
                continue
            tag,block=key.split('_')
            base,x=data[key][0][:2]
            design=extend.extend(base,x,1,0)
            old={i:base[...,None]*np.exp(np.einsum('tij,hj->tih',design,reg[f'{key}_{i}']))
                 for i in (2134,2140,2142)}
            _,new,_,_,_=issue.issue((key,data))
            for j,h in enumerate(laws.H):
                k=key+'_'+str(h)
                d=db[k]
                assert issue.digest(d['y'])==locks[0][k]['labels']==locks[1][k]['labels']
                assert issue.digest(d['v'].astype('int64'))==locks[0][k]['dates']==locks[1][k]['dates']
                preds=dict(zip(issue.NUM,new[j]))
                preds.update({i:m[:,:,h-1] for i,m in old.items()})
                for num,p in preds.items():
                    assert issue.digest(p)==locks[int(num>2143)][k]['forecasts'][str(num)]
                    for method,kind,gap,width in calculate(d,p):
                        yield dict(num=num,branch=tag,h=h,method=method,kind=kind,block=block,
                                   gap=gap,possible=int(gap<=1.e-9),width_ceiling=width)


def main(write):
    issue.intent()
    for name in ('order.py','ORDER.md'):
        bank.ref.frozen(HERE/name)
    receipt=bank.read(issue.OUT/'RECEIPT.json')
    assert bank.ref.digest(issue.OUT/'LOCK.json')==receipt['outputs']['LOCK.json']
    assert abs(floor(np.array([1.,2.,2.,3.]),np.array([3.,1.,1.,3.]),np.ones(4)/4)
               -(.25*q(1.8)+.5*q(.6)))<1.e-12
    rows=pd.DataFrame(make_rows(*inputs.build()))
    assert len(rows)==54*11*5
    info=[]
    for _,g in rows.groupby(['num','branch','h','method','kind']):
        outer=g[~g.block.str.contains('Q')].iloc[0].to_dict()
        wins=g[g.block.str.contains('Q')].possible.sum()
        assert len(g)==(5 if outer['branch']=='full' else 13)
        can=bool(outer['possible'] and outer['width_ceiling']>=9 and 4*wins>=3*(len(g)-1))
        info.append(dict(**outer,wins=wins,can=int(can)))
    cap=pd.DataFrame(info)
    put('order_bounds',rows,write)
    put('order_capacity',cap,write)
    print(cap.groupby(['num','method','kind']).can.sum().unstack([1,2]))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    main(bool(sys.argv[1:]))
