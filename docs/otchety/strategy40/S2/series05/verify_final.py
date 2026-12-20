"""Final calendar and cohort audits of the fifth series."""
import numpy as np
from .verify_loss import hits,previous,confirm


def verify252(p,sig):
    x,s,e=hits(p)
    strong=previous(p)
    d,t,c,u=[np.zeros_like(e) for _ in range(4)]
    for i in range(p.first,len(e)-4):
        if p.calendar[i].weekday()==2:
            for z in range(i,i-3,-1):
                if (p.calendar[i]-p.calendar[z]).days<=2:
                    d[i]|=strong[z]&~strong[z-1]
            d[i]&=~d[max(p.first,i-4):i].any(axis=0)
        for j in range(e.shape[1]):
            t[i,j]=strong[i,j] and (i-p.first+j)%6==0 and p.close[i,j,1]>=p.close[i,j,0]
    for j in range(e.shape[1]):
        past=[]
        for i in np.flatnonzero(e[:,j]):
            known=[v for end,v in past if end<i]
            if len(known)>=5:
                day=i+sorted(known[-5:])[2]
                if day+4<len(e) and not u[day-4:day+5,j].any():
                    c[i,j]=u[day,j]=True
            recovery=p.close[i:i+4,j,45]>=p.close[i,j,0]
            past.append((i+4,np.argmax(recovery)+1 if any(recovery) else 5))
    for k,m in zip('ABCDTU',(e,e,c,d,t,u)):
        confirm(p,sig,k,x,s,m)
    return dict.fromkeys('ABCDTU',2)
