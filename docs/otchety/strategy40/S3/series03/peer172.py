import numpy as np
from roles3 import check,pick
from night3 import walk


def collect(d):
    counts = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','banC','break')}
    def choose(p,held,s,initial,now):
        i = p.day
        dates = [v for v in range(i-5,i) if d['ordinal'][v]-d['ordinal'][v-1]>2]
        stop = i-1 in dates
        names = pick(p)
        changes = dict.fromkeys('ABCDEF',names) if initial else {}
        if stop:
            counts['break'][i,0] = 1
            s.pop('active',None)
        else:
            if p.lead is not None and p.lead!=s.get('fixed'):
                changes['D'] = names
                s['fixed'] = p.lead
            begin = max(dates) if dates else i-6
            pool = [j for j in p.first if all(d['fresh'][begin:i,j])]
            if pool:
                gain = {j:p.close[j]/d['c'][begin,j] for j in pool}
                median = np.median(list(gain.values()))
                leader = min(pool,key=lambda j:(-np.round(gain[j]/median,12),j))
                if pool[0]==leader and s.get('active')!=leader:
                    if not initial:
                        counts['A'][i,leader] = 1
                    s['active'] = leader
                    changes['A'] = names
        if now and not initial:
            prior = d['hh'][i-2].round(12)
            fresh = []
            for j in sorted(p.first):
                path = walk(d,i,i-1,j)
                if path and round(path[0][0],12)>0 and d['fresh'][i-2,j] and 0<prior[j]<1==p.x[j]:
                    fresh.append(j)
            if stop:
                for j in fresh[1:]:
                    counts['B'][i,j] = 1
            changes['E'] = pick(p,set(p.first)-set(fresh[1:]))
            changes['B'] = changes['E'] if stop else names
            for key in 'CF':
                result = names.copy()
                for a,j in zip(sorted(held[key]-names),sorted(names-held[key])):
                    remove = {t-i+5 for t in dates if d['k'][t-1,a] and d['k'][t-1,j]}
                    old,new = walk(d,i,i-5,a),walk(d,i,i-5,j)
                    if not remove or old is None or new is None:
                        continue
                    if key=='C':
                        counts['C'][i,j] = len(remove)
                    def total(path):
                        return round(sum(path[1])+sum(v for t,v in enumerate(path[0])
                                                       if key=='F' or t not in remove),12)
                    if total(new)<=total(old):
                        result.discard(j)
                        result.add(a)
                        if key=='C':
                            counts['banC'][i,j] = 1
                changes[key] = result
        return changes
    r,m = check(d,'ABCDEF',choose)
    return r,m,counts


def schedule(d):
    return collect(d)[:2]
