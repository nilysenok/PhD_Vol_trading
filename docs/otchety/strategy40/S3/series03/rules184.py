import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def action(p,s):
        i = p.day
        out = {}
        if p.init:
            s.update(tape=[],med=[],win=np.zeros(17,int),done=np.zeros(17,int),
                     run=np.zeros(17,bool),gain=np.zeros(17))
            return dict.fromkeys(stats,p.target)
        ok = d['fresh'][i-2]&p.fresh
        x = np.full(17,np.nan)
        x[ok] = np.log(p.close[ok]/d['c'][i-2,ok])
        center = np.nanmedian(x) if ok.any() else np.nan
        s['tape'].append(x)
        s['med'].append(center)
        s['win'][~ok] = s['done'][~ok] = 0
        s['run'] &= ok
        begin = ok&p.active&~d['k'][i-2]
        s['run'][begin] = True
        s['gain'][begin] = 0.
        step = s['run']&p.active
        s['gain'][step] += x[step]-center
        stop = s['run']&~p.active
        sign = s['gain'].round(12)
        s['win'][stop&(sign<0)] = 0
        s['win'][stop&(sign>0)] += 1
        s['done'][stop] += 1
        s['run'][stop] = False
        if p.meeting:
            path = np.array(s['tape'])
            best = np.argmax(np.where(np.isnan(s['med']),-np.inf,np.round(s['med'],12)))
            for k in stats:
                target = p.target.copy()
                pairs = []
                prev = p.previous[k]
                for j,y in zip(np.flatnonzero(prev&~target),np.flatnonzero(target&~prev)):
                    complete = np.isfinite(path[:,[j,y]]).all()
                    delta = path[:,y]-path[:,j]
                    if k in 'AD':
                        cut = max(0.,max(path[:,y])) if k=='A' else 0.
                        allow = complete and np.round(delta.sum()-cut,12)>0
                    elif k in 'CF':
                        allow = s['win' if k=='C' else 'done'][y]>=2
                    else:
                        gain = np.round(delta.sum()-(delta[best] if k=='B' else 0.),12)
                        pairs.append((-gain if complete else np.inf,j,y))
                        target[j],target[y] = True,False
                        continue
                    stats[k][i,y] = 1 if allow else 2
                    if not allow:
                        target[j],target[y] = True,False
                if k in 'BE':
                    s[k] = sorted(pairs)
                out[k] = target
            s['tape'].clear()
            s['med'].clear()
        for k in 'BE':
            if s.get(k):
                _,j,y = s[k].pop(0)
                team = out.setdefault(k,p.previous[k].copy())
                team[j],team[y] = False,True
                stats[k][i,y] = 1
        return out
    r,m = drive(d,'ABCDEF',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
