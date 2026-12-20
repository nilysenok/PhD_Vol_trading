"""Two consecutive slope changes and the last common session before the measurement."""
from collections import Counter
import bisect
import sys
import numpy as np
from stage356 import run,curve8


def prepared(n,folder,view,dates,d,base):
    assert n==358
    windows,coverage=curve8.assemble(view,dates,'normal',3)
    counts=Counter()
    table=np.zeros((len(dates),4),int)
    for i,window in windows.items():
        t=window[-1][0]
        u=bisect.bisect_left(dates,t,hi=i)-1
        assert 1<=u<i and dates[u]<t<=dates[u+1]
        a,b,c=[long-short for _,short,_,long in window]
        table[i]=(1,curve8.sign(b-a),curve8.sign(c-b),u)
        part='first' if dates[i].year<=2018 else 'second'
        counts[part+'_'+str(table[i,1])+'_'+str(table[i,2])]+=1
    table.setflags(write=False)
    return dict(features=dict(bond=table),evidence=dict(family='curve',coverage=dict(coverage,sequence=counts)))


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],prepared)
