import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    free=key in 'ADG'
    for j in np.flatnonzero(team&d['k'][i-1]&(held[-1]!=free)):
        end=i-11 if free else np.flatnonzero(fills[:,j]>0)[-1]//9-1
        if end<5 or end>i-6:
            continue
        def usable(a,b):
            y=d['c'][a:b]
            return (d['fresh'][a:b]&(y>0)&np.isfinite(y)).all(0)
        pool=np.flatnonzero(usable(end-5,end+1))
        m=len(pool)//3
        if m<3 or j not in pool:
            continue
        prices=d['c']
        score=(prices[end,pool]/prices[end-5,pool]).round(12)
        order=pool[np.argsort(-score,kind='stable')]
        lead,mid,tail=order[:m],order[m:-m],order[-m:]
        if not usable(i-11,i)[pool].all():
            continue
        last=prices[i-11:i]
        if free:
            if j not in tail or last[10,j]<=max(last[:10,j]):
                continue
            gain=mid[last[5,mid]>last[0,mid]]
            lost=last[10,gain]<=last[0,gain]
            drop=key=='G' or (2*len(gain)>len(mid) and (key=='D' or 2*lost.sum()>len(gain)))
        else:
            if j not in lead:
                continue
            a=last[5]>last[:5].max(0)
            b=last[10]>last[5:10].max(0)
            if key in 'BEI':
                ids=pool if key=='E' else tail
                wave=b[ids].sum()>a[ids].sum() and 2*b[ids].sum()>len(ids)
                drop=a[j] and not b[j] and (key=='I' or not wave)
            else:
                drop=(2*b[tail].sum()<=m and (key=='J' or
                      (2*a[lead].sum()>m and (key=='F' or 2*b[mid].sum()>len(mid)))))
        if drop:
            trace[j]=1
            team[j]=False
    return team
