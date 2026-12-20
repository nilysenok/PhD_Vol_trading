import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    if i<26:
        return team
    v=d['c'][i-26:i]
    ok=(d['fresh'][i-26:i]&np.isfinite(v)&(v>0)).all(0)
    if ok.sum()<9:
        return team
    cols=np.flatnonzero(ok)
    chart=(v[:,cols]/v[5,cols]).round(12)
    t=6+np.median(chart[6:21],axis=1).argmin()
    group=cols[chart[t]<1]
    if 2*len(group)<=len(cols):
        return team
    days=np.where(chart[t+1:,chart[t]<1]>=1,np.arange(t+1,26)[:,None],26).min(0)
    half=np.sort(days)[len(group)//2]
    first=(v[5,group]/v[0,group]).round(12).argmax()
    last=(v[25,group]/v[t,group]).round(12).argmax()
    worst=(v[t,group]/v[5,group]).round(12).argmin()
    for pos,j in enumerate(group):
        if not team[j] or not d['k'][i-1,j] or held[-1,j]!=(key in 'CFJ'):
            continue
        r=days[pos]
        if key in 'ADG':
            drop=(key=='G' or r==25) and (key=='D' or half==25)
        elif key in 'BEI':
            special=pos==last and (key=='E' or (key=='B' and days[worst]==26
                        and r<np.delete(days,pos).min()))
            drop=half>25 and r<=25 and not special
        else:
            drop=(r==26 and (key=='J' or half<=25) and (key=='F' or pos==first))
        if drop:
            trace[j]=1
            team[j]=False
    return team
