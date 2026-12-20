import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    p.raw=key
    policy='ABCABCDEF'['ABCDEFGIJ'.index(key)]
    return apply(d,p,policy,s,old,held,fills,trace,entry,recover)


from daily3 import frame


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    if i<=t or not d['fresh'][i,j]:
        return
    last=d['c'][i,j].round(12)
    if key=='A':
        if d['fresh'][t,j] and last<d['c'][t,j].round(12):
            return True
        return
    if not d['fresh'][i-1,j]:
        return
    prev=d['c'][i-1,j].round(12)
    if key=='B':
        if last>prev and p.valid[j]:
            past=frame(d,i)
            if past.valid[j]:
                before=list(past.first).index(j)
                if list(p.first).index(j)>before:
                    return [before,last,False]
    elif np.isfinite(d['hour_c'][i,0,j]):
        lo,hi=sorted(d['hour_o'][[i,t],[0,h],j].round(12))
        if last<lo<hi<=prev:
            return [lo,hi,False]


def recover(d,p,key,j,sale,level):
    i=p.day-1
    first=p.raw in 'DEF'
    last=d['c'][i,j].round(12)
    ok=d['fresh'][i,j]
    if key=='A':
        price=d['hour_o'][sale//9,sale%9,j].round(12)
        if first:
            return ok and last>price
        return i>sale//9 and ok and d['fresh'][i-1,j] and last>d['c'][i-1,j].round(12)>price
    if level[2]:
        return ok and (last>level[1] if key=='B' else last>=level[1])
    if key=='B':
        level[2]=j in p.first[:level[0]+1]
    else:
        level[2]=ok and last>=level[0]
    return first and level[2]
