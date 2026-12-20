"""Consecutive triples. A missing value or broken link disables the full sequence."""
from collections import Counter
import numpy as np
from stage353 import main,amount


def prepared(n,folder,view,dates,d,base):
    assert n==355
    feed,pubs,coverage=amount(view,dates)
    table=np.zeros((len(dates),4),np.int8)
    counts=Counter()
    for i in np.flatnonzero(feed[:,5]):
        rows=view(dates[i])
        if len(rows)<3:
            counts['need_three']+=1
            continue
        (p,u,_,a),(q,v,_,b),(r,w,_,c)=rows[-3:]
        assert p<q<r<dates[i] and r==pubs[i] and u<v<w and (w-v).days<=10
        assert feed[i,6]==(c>b)-(c<b)
        if (v-u).days>10 or a is None:
            counts['first_gap']+=1
            continue
        assert min(a,b,c)>0
        table[i]=(1,feed[i,1],(b>a)-(b<a),feed[i,6])
        part='first' if dates[i].year<=2018 else 'second'
        counts[part+'_'+'_'.join(map(str,table[i,1:]))]+=1
    assert sum(counts.values())==int(feed[:,5].sum())
    table.setflags(write=False)
    return dict(features=dict(ru=table),evidence=dict(family='ruonia',coverage=dict(coverage,sequence=counts)))


if __name__=='__main__':
    main(prepared)
