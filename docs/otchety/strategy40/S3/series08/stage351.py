"""Two consecutive rate changes only. Do not retrain the 350 screen."""
from unittest.mock import patch
from collections import Counter
import sys
import numpy as np
from flow8 import previous,describe,freeze,limits,flow3,s
import driver8,screen8


def prepared(n,folder,view,dates,d,base):
    assert n in (351,352)
    latest,pubs,coverage=screen8.projection(view,dates)
    table=np.zeros((len(dates),3),np.int8)
    counts=Counter()
    for i in np.flatnonzero(latest[:,0]):
        rows=view(dates[i])
        if len(rows)<3:
            counts['need_three']+=1
            continue
        (p,u,a,_),(q,v,b,_),(r,w,c,_)=rows[-3:]
        assert p<q<r<dates[i] and r==pubs[i] and u<v<w and (w-v).days<=10
        assert latest[i,1]==(c>b)-(c<b)
        if (v-u).days>10:
            counts['old_first']+=1
            continue
        table[i]=(1,(b>a)-(b<a),(c>b)-(c<b))
        part='first' if dates[i].year<=2018 else 'second'
        counts[part+'_'+str(table[i,1])+'_'+str(table[i,2])]+=1
    assert sum(counts.values())==int(latest[:,0].sum())
    table.setflags(write=False)
    return dict(features=dict(ru=table),evidence=dict(family='ruonia',coverage=dict(coverage,sequence=counts)))


if __name__=='__main__':
    with patch.object(flow3,'previous',previous),patch.object(flow3,'describe',describe), \
         patch.object(flow3,'freeze',freeze),patch.object(flow3,'limits',limits), \
         patch.object(screen8,'before',prepared):
        s.main(int(sys.argv[1]),sys.argv[2],driver8.setup)
