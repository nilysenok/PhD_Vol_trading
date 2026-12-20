"""Reconstruct morning assignments with no calls to the submitted rules."""
from fractions import Fraction
from statistics import median
import numpy as np
from audit import integer,amount
from .verify_loss import hits,confirm


def turnover(p,i,j,k,cfg):
    t=(p.high if cfg.upper else p.low)
    prior=[t[d,j,k]*p.volume[d,j,k] for d in range(i-40,i)
           if np.isfinite(t[d,j,k]+p.close[d,j,-1])]
    return Fraction(str(median(prior[-20:]))) if len(prior)>=20 else 0


def verify242(p,sig):
    x,s,e=hits(p)
    for k in 'ABCDUVW':
        confirm(p,sig,k,x,s,e)

    def verify_ceiling(key,i,j,cfg,normal):
        if key not in 'CW':
            return normal
        return min(turnover(p,i,j,k,cfg) for k in (2+cfg.delay,4+2*cfg.delay))

    def retry_slots(key,b,entries,cfg):
        projected=entries.copy()
        k=2+cfg.delay
        for row in b:
            d,j=int(row['day']),int(row['j'])
            i=d+p.first
            if key=='D' or row['status']=='no_budget':
                assert not any(row[v] for v in ('posted','frozen','retry','reposted','primary','reason'))
                continue
            assert row['primary']==k
            level=(p.low if key in ['B','V'] else p.close)[i,j,1]
            o,low=p.open[i,j,k],p.low[i,j,k]
            assert level==row['passive']
            reason=('sub_lot' if row['posted']==0 else 'no_open' if not np.isfinite(o)
                    else 'no_fill' if low>=level else 'uncertain' if key in 'UVW' and o>=level else '')
            assert row['reason']==reason
            expired=reason in ['no_fill','uncertain']
            assert row['cancel_after']==k*expired and row['cancelled']==(k+1)*expired
            repeat=reason=='no_fill' and key in ['C','W']
            if repeat:
                projected[d,j]=k+2
                assert row['retry']==4+2*cfg.delay and row['buy']>row['cancelled']
            else:
                assert row['retry']==row['reposted']==0
        return projected

    def submitted(row,key,i,j,k,money,lot,cfg):
        limit=Fraction(str(row['passive']))
        q=money//(limit*lot)*lot
        assert row['frozen']==integer(money)==row['limit'] and q==row['posted']
        if row['retry']:
            protect=limit*201/200
            qty=money//(protect*lot*(10000+cfg.bp)/10000)*lot
            assert row['reposted']==qty
            o=p.open[i,j,k]
            why=('sub_lot' if not qty else 'no_open' if not np.isfinite(o)
                 else 'guard' if Fraction(str(o))>protect else None)
            if why:
                assert row['status']==why
                return None
            assert row['route']=='market'
            return o,qty
        if row['reason']:
            assert row['status']==row['reason']
            return None
        assert row['route']=='limit' and k==row['primary']
        return row['passive'],q

    p.verify_ceiling=verify_ceiling
    p.retry_slots=retry_slots
    p.submitted=submitted
    return {k:np.full(e[p.first:].shape,2) for k in 'ABCDUVW'}
