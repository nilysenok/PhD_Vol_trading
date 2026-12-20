import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    keep=set(p.base)
    left,right=d['metals'][i-1:i+1]
    if right[0]!=1 or (left[0]!=1 and key not in ('B','E','I')):
        return keep
    def read(row):
        sorted_returns=sorted(np.round(z,10) for z in row[14:])
        return (list(row[10:14]).count(1),list(row[10:14]).count(-1),sorted_returns,
                np.round(sum(sorted_returns),10),np.round((sorted_returns[1]+sorted_returns[2])*.5,10))
    a,_,_,b,c=read(left)
    up,down,data,total,mid=read(right)
    if key=='B':
        action=total>0 and sum(np.round(sum(data[:j]+data[j+1:]),10)<=0 for j in range(4))==1
    else:
        action={'A':up==down==2 and a==4,'D':up==down==2,'G':b>0>=total,
                'E':up==1,'I':total>0,'C':up<=a or mid>=c,'F':up<=a,'J':total<=b}[key]
    if action:
        for j in p.base:
            if key in 'CFJ':
                if not held[-1,j] or not all(d['fresh'][i-2:i,j]):
                    continue
                if np.round(d['c'][i-2,j],12)<=np.round(d['c'][i-1,j],12):
                    continue
            elif held[-1,j]:
                continue
            trace[j]=1
            keep.remove(j)
    return keep
