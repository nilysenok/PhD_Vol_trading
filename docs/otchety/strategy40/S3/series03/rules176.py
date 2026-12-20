import numpy as np
from roles3 import drive


def collect(d):
    stats = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def action(p,s):
        i = p.day
        out = {}
        if p.init:
            return dict.fromkeys(stats,p.target)
        def first(score,subset):
            ids = np.flatnonzero(subset)
            if not len(ids):
                return None
            which = ids[score[ids]==score[ids].max()]
            return int(which[0]) if len(which)==1 else None
        admit = p.target.sum()==3 and first(p.x,p.valid)!=None and (
            p.valid.sum()==3 or p.x[p.first[2]]!=p.x[p.first[3]])
        prev = p.previous['H']
        left = p.full&prev
        right = p.full&~prev
        b = (first(p.y,left),first(p.y,right),first(p.y,p.full))
        if admit and left.sum()==3 and right.sum()>=3 and None not in b:
            if 'groups' in s and np.array_equal(s['groups'],np.stack((left,right))):
                x,y,z = s['score']
                for k,ok in (('B',x!=b[0] and y!=b[1]),('E',z!=b[2])):
                    stats[k][i,b[2]] = 1 if ok else 2
                    if ok:
                        out[k] = p.target
            s.update(groups=np.stack((left,right)),score=b)
        else:
            s.pop('groups',None)
        if not (p.meeting and admit and first(p.x,p.full)==first(p.y,p.full)==p.lead):
            return out
        j = p.lead
        before = d['hh'][i-6].round(12)
        rest = p.full.copy()
        rest[j] = False
        on,off = rest&d['k'][i-6],rest&~d['k'][i-6]
        if on.any() and off.any() and (before[p.full]>0).all() and np.isfinite(before[p.full]).all():
            gain = (p.x-before).round(12)
            for k,tests in (('A',(on,off)),('D',(rest,))):
                ok = all(gain[j]>np.round(np.median(gain[row]),12) for row in tests)
                stats[k][i,j] = 1 if ok else 2
                if ok:
                    out[k] = p.target
        if left.sum()==3 and right.any():
            q = p.close[right]/d['c'][i-6,right]
            y = np.full(17,np.nan)
            y[right] = (q/np.median(q)).round(12)
            ok = first(y,right)==first(p.x,right)==j
            out['F'] = p.target
            stats['F'][i,j] = 1
            stats['C'][i,j] = 1 if ok else 2
            if ok:
                out['C'] = p.target
        return out
    r,m = drive(d,'ABCDEF',action)
    return r,m,stats


def schedule(d):
    return collect(d)[:2]
