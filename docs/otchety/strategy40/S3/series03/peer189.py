import numpy as np
from roles3 import check,pick


def collect(d):
    trace = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEFGIJ'}
    def update(p,held,s,initial,now):
        i = p.day
        names = pick(p)
        out = {}
        if initial:
            return dict.fromkeys(trace,names)
        lost,added = set(),set()
        for j in range(17):
            last = d['hour_k'][i-2,8,j]
            for u,x in enumerate(d['hour_k'][i-1,:,j]):
                if not x:
                    added.discard(j)
                    lost.add(j)
                elif not last and np.isfinite(d['hour_c'][i-1,u,j]):
                    added.add(j)
                last = x
        source = names if now else held['H']
        chosen = {tag:set() for tag in 'BEI'}
        for j in source:
            prices = d['hour_o'][i-5:i,0,j]
            if not all(d['fresh'][i-6:i,j]) or not np.isfinite(prices).all():
                continue
            opened = sum(np.log(v/d['c'][i-6+h,j]) for h,v in enumerate(prices))
            session = sum(np.log(d['c'][i-5+h,j]/v) for h,v in enumerate(prices))
            if np.round(opened,12)>0:
                chosen['E'].add(j)
            if np.round(session,12)>0:
                chosen['I'].add(j)
        chosen['B'] = chosen['E']&chosen['I']|((chosen['E']^chosen['I'])&held['B'])
        for tag,group in chosen.items():
            if group!=held[tag] or now:
                out[tag] = group
            for j in group:
                trace[tag][i,j] = 2 if tag=='B' and j not in chosen['E']&chosen['I'] else 1
        new = p.price and p.lead is None and p.price[0] in p.active
        org = p.price[0] if new else None
        change = org is not None and org!=s.get('before')
        s['before'] = org
        if change:
            out['D'] = names&p.active
        for tag in ('A','G'):
            if held[tag]:
                group = held[tag]-lost
                if group and ((tag=='A' and change) or (tag=='G' and now)):
                    group = names&p.active
                if group!=held[tag]:
                    out[tag] = group
                    for j in held[tag]-group:
                        trace[tag][i,j] = 4
            else:
                positive,early = [],[]
                for j in added:
                    if all(d['fresh'][i-2:i,j]):
                        opening = np.round(d['hour_o'][i-1,0,j],12)
                        if opening>np.round(d['c'][i-2,j],12):
                            early.append(j)
                        if np.round(d['c'][i-1,j],12)>opening:
                            positive.append(j)
                if any(a!=b for a in early for b in positive):
                    take = [j for j in p.first if j in added&p.passed][:3]
                    if take:
                        out[tag] = set(take)
                        for j in take:
                            trace[tag][i,j] = 3
        for tag in ('C','F','J'):
            lane = s.setdefault(tag,dict(used=0,line=[]))
            if 'leader' in lane and (lane['leader'] in lost or not d['hour_k'][i-2,8,lane['leader']]):
                lane['used'] = 0
                del lane['leader']
            line = [j for j in lane['line'] if j not in lost]+sorted(added)
            lane['line'] = line
            if now:
                group = held[tag]&names
                for j in (sorted(p.active) if tag=='F' else line):
                    if j not in names-held[tag]:
                        continue
                    if lane['used']==3:
                        trace[tag][i,j] = 6
                    else:
                        trace[tag][i,j] = 5
                        group.add(j)
                        if tag!='J':
                            lane.setdefault('leader',p.lead)
                            lane['used'] += 1
                    break
                lane['line'] = [j for j in line if j not in group]
                out[tag] = group
        return out
    r,m = check(d,'ABCDEFGIJ',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
