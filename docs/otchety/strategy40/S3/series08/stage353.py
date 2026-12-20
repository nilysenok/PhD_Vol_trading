"""Separate rate availability from borrowing volume in each released pair."""
from collections import Counter
from dataclasses import replace
from unittest.mock import patch
import math
import sys
import numpy as np
from flow8 import previous,describe,freeze,limits,flow3,s
import driver8,screen8


def amount(view,dates):
    rate,dates_seen,coverage=screen8.projection(view,dates)
    feed=np.column_stack((rate,np.zeros((len(dates),4))))
    stats=Counter()
    for i in np.flatnonzero(rate[:,0]):
        part='first_' if dates[i].year<=2018 else 'second_'
        stats[part+'rate']+=1
        (p,u,_,a),(q,v,_,b)=view(dates[i])[-2:]
        assert q==dates_seen[i] and p<q<dates[i] and u<v and (v-u).days<=10
        if a is None or b is None:
            stats[part+'gap']+=1
            stats[part+'prior_missing']+=int(a is None)
            stats[part+'latest_missing']+=int(b is None)
            dates_seen[i]=None
            continue
        assert min(a,b)>0
        feed[i,5:]=1,(b>a)-(b<a),float(a),math.log(float(b/a))
        stats[part+'amount']+=1
        stats[part+'zero']+=int(a==b)
    assert (feed[:,5]<=feed[:,0]).all() and not feed[feed[:,5]==0,5:].any()
    return feed,dates_seen,dict(coverage,amount=stats)


base_queries=screen8.queries


def queries(d,base,dates,feed):
    original,counts=base_queries(d,base,dates,feed[:,:5])
    result=[]
    for i,j,price,r in original:
        a,_,previous,change=feed[i,5:]
        x=(*r.x,*r.z,float(previous),float(a))
        if r.x[-1]:
            counts[r.symbol]['rate']+=1
        if a:
            counts[r.symbol]['amount']+=1
        result.append((i,j,price,replace(r,x=x,z=(float(change),))))
    return result,counts


def prepared(n,folder,view,dates,d,base):
    assert n in (353,354)
    feed,pubs,coverage=amount(view,dates)
    evidence=dict(family='ruonia',coverage=coverage)
    if n==353:
        late=np.vstack((np.zeros((1,9)),feed[:-1]))
        bundles=[('normal',feed,pubs),('late',late,[None]+pubs[:-1])]
        with patch.object(screen8,'queries',queries):
            evidence['screens']=screen8.examine(folder,dates,d,base,bundles)
    facts=feed[:,[5,1,6]].copy()
    facts[feed[:,5]==0]=0
    facts.setflags(write=False)
    return dict(features=dict(ru=facts),evidence=evidence)


def main(screen):
    with patch.object(flow3,'previous',previous),patch.object(flow3,'describe',describe), \
         patch.object(flow3,'freeze',freeze),patch.object(flow3,'limits',limits), \
         patch.object(screen8,'before',screen):
        s.main(int(sys.argv[1]),sys.argv[2],driver8.setup)


if __name__=='__main__':
    main(prepared)
