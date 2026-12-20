"""One entry order and one or two realized changes of long inventory."""
from dataclasses import replace
import numpy as np
from book import Rule,shock
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    x,s,e=shock(ref,np.where(p.present[:,:,1:3].all(2),c,np.nan))
    a=Rule(ref,x,s,e,e,np.full_like(c,np.inf),c,3,19)
    return dict(A=a,B=replace(a,exit='scale_out'),C=replace(a,exit='offset'),D=replace(a,end=9))


def detail(p,b):
    result={}
    for k in 'BC':
        rows=b[k]
        early=rows['partial']>0
        mask=rows['day']<p.split
        result[k]=dict(halves=[(early&m).sum() for m in (mask,~mask)],cash=rows['pcash'].sum()/100,
                       total=rows['credit'].sum()/100,fee=rows['pfee'].sum()/100,
                       saved=rows['saved'].sum()/100)
    return result
