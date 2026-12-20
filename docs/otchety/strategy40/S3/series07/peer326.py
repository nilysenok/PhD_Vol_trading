import numpy as np

LIVE = "ABCDEFGIJ"


from daily3 import view
from datetime import date


def review(d,p,key,s,old,held,fills,trace):
    i=p.day-1
    z=d['index_notice']
    ans=set(p.base)
    if key not in 'DEF':
        if not z[i,8] or (key in 'ABC' and not sum(z[i,1:3])):
            return ans
        seq=[]
        for u in range(i-1,-1,-1):
            if not z[u,0]:
                break
            seq.append(u)
        if not seq:
            return ans
        start=min(seq)
        before=start-1
        issued=date.fromordinal(int(z[i,9]))
        if z[before,6]==issued.month and z[before,7]==issued.day:
            before-=1
    else:
        m,day=z[i,6:8]
        if not m or m%3 or day<16:
            return ans
        start=i
        while start and z[start-1,6]==m:
            start-=1
        if start==i or any(z[j,7]>=16 for j in range(start,i)):
            return ans
        before=start-1
    if before<0 or not d['row'][start]:
        return ans
    def quote(j,u,op=False):
        v=d['hour_o'][u,0,j] if op else d['hour_c'][u,8,j]
        r=np.round(v,12)
        if r>0 and np.isfinite(r):
            return r
    if key in 'ADG':
        for j in p.base:
            a,b,c=[quote(j,h) for h in (before,i-1,i)]
            if not held[-1,j] and a and b and c and c<=a<b:
                ans.remove(j)
    elif key in 'BEI':
        odds={j:(quote(j,i,True),quote(j,i)) for j in range(17)}
        group=[j for j in odds if None not in odds[j]]
        if len(group)>=9 and sum(odds[j][0]>odds[j][1] for j in group)>len(group)//2:
            for j in p.base.intersection(group):
                if held[-1,j] and (key!='B' or odds[j][1]<=odds[j][0]):
                    ans.remove(j)
    else:
        old_head,new_head=[view(d,u).lead for u in (start,i)]
        if old_head in p.base and new_head is not None and new_head!=old_head:
            if not held[-1,old_head] and 1 in fills[9*start:,old_head]:
                ans.remove(old_head)
    for j in p.base-ans:
        trace[j]=1
    return ans
