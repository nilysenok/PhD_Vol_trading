"""K707. Marginal moments and calendar support, no evaluation outcomes."""
import numpy as np
from .queue703 import FLAGS


def moments(y,q,xp):
    event=y>4*q
    r=y/q
    return np.column_stack((~event,event,np.where(event,0.,r),
                            np.where(event,r-4.,0.),y/xp))


def verify_mass(total):
    n,k,a,b,_=total
    if n+k==0:
        return
    p=k/(n+k)
    usual=(1.-p)*(a/n) if n else 0.
    excess=p*(4.+b/k) if k else 0.
    if not np.isclose(usual+excess,(a+4*k+b)/(n+k),rtol=1.e-11,atol=1.e-11):
        raise ValueError('incompatible moments')


def support(d,event):
    return dict(n=len(d),dates=len(np.unique(d)),n0=int((~event).sum()),n1=int(event.sum()),
                d0=len(np.unique(d[~event])),d1=len(np.unique(d[event])))


def audit(v,y,q,c,xp,requests,names):
    t,i=np.nonzero(~np.isnat(v)&(c[:,:,0]==1))
    w=v[t,i]
    raw=moments(y[t,i],q[t,i],xp[t,i])
    event=raw[:,1].astype(bool)
    for j,name in enumerate(names):
        own=i==j
        donor=~own
        sums=raw[donor].sum(0)
        verify_mass(sums)
        verify_mass(raw[own].sum(0))
        mine=support(w[own],event[own])
        parent=support(w[donor],event[donor])
        current=int(requests[:,j,0].sum())
        available=(parent['dates']>=22 and min(parent['d0'],parent['d1'])>=2
                   and sums[2]>0.)
        stats={}
        for k,letter in enumerate(FLAGS):
            for value in (0,1):
                mask=own&(c[t,i,k+2]==value)
                cell=support(w[mask],event[mask])
                for a,b in cell.items():
                    stats[f'{letter}{value}_{a}']=b
        yield dict(ticker=name,**mine,last=str(w[own].max()) if own.any() else '',
                   **{'parent_'+k:a for k,a in parent.items()},
                   parent_last=str(w[donor].max()) if donor.any() else '',
                   sum0_positive=int(sums[2]>0.),requests=len(requests),usable=current,
                   active=int(available and mine['n']>0 and current>0),
                   reliable=int(min(stats['M0_d1'],stats['M1_d1'])>=2),**stats)


def decisions(rows):
    by=rows.groupby(['branch','h','block'])
    if not by.ticker.nunique().eq(17).all() or not by.size().eq(17).all():
        raise ValueError('roster')
    for (tag,h),a in by.active.min().groupby(level=[0,1]):
        inner=a.index.get_level_values(2).str.contains('Q')
        n=int(inner.sum())
        assert n=={'full':4,'T2019':12}[tag]
        wins=int(a[inner].sum())
        outer=int(a[~inner].item())
        yield dict(branch=tag,h=h,n=n,wins=wins,outer=outer,
                   passed=int(outer and wins*4>=n*3))
