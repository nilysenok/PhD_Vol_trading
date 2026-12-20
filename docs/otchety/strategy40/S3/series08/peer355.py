import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    team=set(p.base)
    i=p.day
    known,price,oldvol,newvol=d['ru'][i]
    if not known:
        return team
    v={}
    for j in p.first:
        x=d['c'][i-4:i,j].round(12)
        if all(d['fresh'][i-4:i,j]) and min(x)>0 and all(np.isfinite(x)):
            v[j]=tuple(x)
    if len(v)<9:
        return team
    owned=set(np.where(held[-1])[0])
    free=(team&set(v))-owned
    earlier=set(np.where(d['k'][i-2])[0])
    if key in ('A','G','D'):
        if price==1 or (key!='D' and (oldvol,newvol)!=(-1,1)):
            return team
        ratio={j:np.round(v[j][3]/v[j][2],12) for j in free}
        down=[j for j in free if ratio[j]<1]
        potential=(set(p.first[:3])&set(v)&p.active&p.passed)-team-owned
        better=[j for j in potential if p.x[j]==1 and max(v[j][:3])<v[j][3]]
        if not down or not better:
            return team
        remove={min(down,key=lambda j:(ratio[j],j))}
        if key in ('A','D'):
            team.add(min(better))
            trace[min(better)]=2
    elif key in ('B','I','E'):
        if price==1:
            return team
        moves={j:np.round(b/a,12) for j,(a,b,c,t) in v.items()}
        rising=sorted((j for j in v if moves[j]>1),key=lambda j:(-moves[j],j))
        relief={'B':oldvol==-1 and newvol==1,'E':newvol==1,'I':True}
        if len(rising)>1:
            a,b,c,t=v[rising[1]]
            if c<min(b,t) and relief[key]:
                return team
        remove=free&p.prev&earlier&p.active
    else:
        if price!=1 or key=='C' and (oldvol,newvol)!=(-1,-1) or key=='F' and newvol!=-1:
            return team
        rising={j for j in p.active-earlier if j in v and v[j][-1]>v[j][-2]}
        remove=free&rising if len(rising)>1 else set()
    for j in remove:
        trace[j]=1
    return team-remove
