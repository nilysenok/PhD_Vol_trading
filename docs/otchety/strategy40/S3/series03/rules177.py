import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def action(p,s):
        i = p.day
        out = {}
        from daily3 import take
        u = slice(i-6,i)
        clean = np.isfinite(d['hour_c'][u]+d['hour_o'][u]).all(1)&d['fresh'][u]&(
            d['hh'][u].round(12)>0)&np.isfinite(d['hh'][u])
        full = clean.all(0)
        if p.meeting:
            usual = take(p,full)
            out.update(A=usual,D=usual,E=usual,C=p.target,F=p.target)
            if full.any() and not p.init:
                extra = np.zeros_like(full)
                for j in np.flatnonzero(~full&p.active&clean[-2:].all(0)):
                    begin = i-5+np.flatnonzero(~clean[:,j])[-1]
                    returns = (p.close/d['c'][begin]).round(12)
                    extra[j] = returns[j]>returns[full].max()
                    stats['A'][i,j] = 1 if extra[j] else 2
                out['A'] = take(p,full|extra)
            allowed = full&s.get('eligible',full)
            wait = full&~allowed
            out['B'] = take(p,allowed)
            stats['E'][i,wait] = 1
            s.update(eligible=full,eligible_now=allowed,pool=wait,price=p.close)
        else:
            s['pool'] &= full
            s['eligible_now'] &= full
            new = s['pool']&(p.close.round(12)>s['price'].round(12))
            if new.any():
                s['eligible_now'] |= new
                s['pool'] &= ~new
                out['B'] = take(p,s['eligible_now'])
                stats['B'][i,new] = 1
        ids = p.first[full[p.first]]
        if len(ids) and not p.init:
            j = ids[0]
            prior = d['hh'][i-2].round(12)
            if not s['last'][j] and p.passed[j]:
                assess = np.flatnonzero(full)
                for k in 'CF':
                    old = out.get(k,p.previous[k]).copy()
                    if old[j]:
                        continue
                    if k=='C' and assess[prior[assess].argmax()]!=j:
                        stats[k][i,j] = 2
                        continue
                    if old.sum()==3:
                        rank = np.where(p.valid,p.x,-np.inf)
                        back = np.flatnonzero(old)[::-1]
                        old[back[rank[back].argmin()]] = False
                    old[j] = True
                    out[k] = old
                    stats[k][i,j] = 1
        s['last'] = full
        return out
    r,m = drive(d,'ABCDEF',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
