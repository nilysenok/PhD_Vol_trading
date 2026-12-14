"""Independent six-table B API from an already compared A, no trading calls."""
import math
import pandas as pd
from revision_counter_check_rank import ranking,contrasts,PAIRS
from revision_counter_check_money import costs,openings
from revision_market_check_core import need,close
KEYS=dict(U=['i','t','entry'],S=['i','p'],V=['a','b','p','kind'],W=['a','b','side','state'],C=['i','period'],O=['i','t','entry'])
INTS=set('i a b p rank top1 top5 top10 n removed open open_removed out_a out_b both'.split())
STRINGS=set('t entry at kind side state period'.split())


def publication(name,frame):
    frame=frame.sort_values(KEYS[name],kind='stable').reset_index(drop=True);need(not frame.duplicated(KEYS[name]).any(),'Duplicate B key')
    for key in frame:
        if name=='O' and key=='n':frame[key]=pd.array(frame[key],dtype='Int64')
        elif key in INTS:frame[key]=frame[key].astype('int64')
        elif key not in STRINGS:frame[key]=frame[key].astype('float64')
    return frame


def validate(s,v,status):
    for a,b in PAIRS:
        if status[f'{a}/{b}']=='unavailable':continue
        for p in (1,5,10):
            rows=v.loc[(v.a==a)&(v.b==b)&(v.p==p)]
            for i,net,k,removed in ((a,'net_a','k_a','out_a'),(b,'net_b','k_b','out_b')):
                expected=s.loc[(s.i==i)&(s.p==p)].iloc[0];close(math.fsum(float(x) for x in rows[net]),expected.top+expected.k);close(math.fsum(float(x) for x in rows[k]),expected.k)
                need(sum(int(x) for x in rows[removed])+sum(int(x) for x in rows.both)==expected.removed,'Removed pair totals')


def derive(D,T,F,positions,ref):
    u,s,ranks=ranking(T);v,w,status=contrasts(T,F,ranks,ref);c=costs(D);o=openings(T,F,positions)
    validate(s,v,status)
    result={name:publication(name,frame) for name,frame in dict(U=u,S=s,V=v,W=w,C=c,O=o).items()};result['V'].attrs['pairs']=status
    return result
