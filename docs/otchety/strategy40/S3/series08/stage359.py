"""Twice the deviation of the middle yield from the line through both endpoints."""
from unittest.mock import patch
import sys
import numpy as np
from stage356 import run,curve8,screen8


def bend(old,new):
    a,b,c=old[1:]
    x,y,z=new[1:]
    return 39*((y-b)-(x-a))-7*((z-c)-(x-a))


def bow(view,dates,scope):
    valid,stats=curve8.assemble(view,dates,scope)
    feed=np.zeros((len(dates),10))
    pubs=[None]*len(dates)
    for i,(old,new) in valid.items():
        t,x,y,z=new
        _,a,b,c=old
        change=bend(old,new)
        feed[i]=(1,curve8.sign(x-a),float(2*change/39),(dates[i]-t).days,float(x),
                 float(x-a),float(z-x),float((z-x)-(c-a)),curve8.sign(z-c),curve8.sign(change))
        pubs[i]=t
    return feed,pubs,stats


def queries(d,base,dates,feed):
    original,counts=curve8.queries(d,base,dates,feed)
    result=[]
    for i,j,price,r in original:
        x=(*r.x[:-1],float(feed[i,6]),float(feed[i,7]),r.x[-1])
        result.append((i,j,price,curve8.replace(r,x=x)))
    return result,counts


def prepared(n,folder,view,dates,d,base):
    assert n==359
    feeds,coverage=curve8.deliver(view,dates,bow)
    with patch.object(screen8,'queries',queries):
        scores=screen8.examine(folder,dates,d,base,feeds)
    evidence=dict(family='curve',coverage=coverage,screens=scores)
    feed=feeds[0][1]
    facts=feed[:,[0,1,8,9]].copy()
    facts.setflags(write=False)
    return dict(features=dict(bond=facts),evidence=evidence)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],prepared)
