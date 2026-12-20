import numpy as np

LIVE = "ABCDEFGIJ"


from rules330 import choices


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    o,c=d['hour_o'],d['hour_c']
    occupied=team&held[-1]
    if i<131 or not occupied.any():
        return team
    for j in np.flatnonzero(team&(held[-1] if key in 'BEI' else ~held[-1])):
        owners=np.flatnonzero(occupied&(np.arange(17)!=j))
        status=choices(d,i,j,owners)
        if 'G' not in status:
            continue
        linked='A' in status
        if key in 'ADG':
            first,last=o[i-5:i,:,j],c[i-5:i,:,j]
            if not (np.isfinite(first)&np.isfinite(last)&(first>0)&(last>0)).all():
                continue
            adverse=np.rint(np.log(last[:,8]/first[:,0])*1.e12).sum()<=0
        elif key in 'BEI':
            group=np.r_[j,owners]
            first,last=o[i-1,0,group],c[i-2,8,group]
            if not (np.isfinite(first)&np.isfinite(last)&(first>0)&(last>0)).all():
                continue
            down=first.round(12)<last.round(12)
            adverse=down[0] and down[1:].any()
        else:
            first,last=o[i-2:i,0,j],c[i-3:i-1,8,j]
            if not (np.isfinite(first)&np.isfinite(last)&(first>0)&(last>0)).all():
                continue
            adverse=(first.round(12)>last.round(12)).all()
        if key in 'DEF':
            stop=linked
        elif key in 'GIJ':
            stop=adverse
        else:
            stop=linked or adverse if key=='A' else linked and adverse
        if stop:
            team[j]=False
            trace[j]=1
    return team
