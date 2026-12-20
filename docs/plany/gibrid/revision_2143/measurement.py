"""Finite conditional distributions. Synthetic checks only, no forecast releases."""
import sys
import numpy as np
import pandas as pd
from .contrast import put


def compare(case,y,p,mask):
    # F=1, G=2, latent mean 1. All weights conditional on the specified mask.
    w=p*mask
    prob=w.sum()
    assert prob>0
    w=w/prob
    q=lambda x:x-1.-np.log(x)
    g=q(y)-q(y/2)
    other=.5*y-np.log(2)
    assert np.max(abs(g-other))<1.e-14
    avg=np.dot(w,g)
    d=np.dot(w,y)
    assert abs(avg-(.5*d-np.log(2)))<1.e-14
    return dict(case=case,probability=prob,conditional_mean=d,loss1=np.dot(w,q(y)),
                loss2=np.dot(w,q(y/2)),gain2=avg,variance=np.dot(w,(g-avg)**2))


def main(write):
    rows=[]
    for case,y,p in [('exact',[1.],[1.]),('noise',[.5,3.],[.8,.2]),('other',[.5,5.5],[.9,.1])]:
        y,p=np.array(y),np.array(p)
        assert abs(np.dot(y,p)-1.)<1.e-14
        rows.append(compare(case,y,p,np.ones_like(p)))
        if len(y)>1:
            rows.append(compare(case+'_tail',y,p,y>2))
            rows.append(compare(case+'_rest',y,p,y<=2))
            # High measurements always kept. Only 1/4 of low ones are observed.
            rows.append(compare(case+'_missing',y,p,np.where(y>2,1.,.25)))
            assert abs(sum(x['probability']*x['gain2'] for x in rows[-3:-1])-rows[0]['gain2'])<1.e-14
    assert all(abs(rows[i]['gain2']-rows[0]['gain2'])<1.e-14 for i in [1,5])
    assert rows[0]['gain2']<0<rows[4]['gain2'] and rows[2]['gain2']>0
    put('measurement',pd.DataFrame(rows),write)
    print('PASS conditional proxy, tail and mask identities')


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    main(bool(sys.argv[1:]))
