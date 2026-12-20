from roles3 import check,pick
import numpy as np
import math
import statistics


def collect(d):
    starts = {k:{} for k in 'ABCDE'}
    episodes = {}
    memory = {}
    proof = dict.fromkeys(('B','C','banB','banC'))
    for tag in proof:
        proof[tag] = np.zeros_like(d['hh'],int)
    def choose(p,held,s,first,now):
        if not now:
            return {}
        base = pick(p)
        out = {}
        for k,history in starts.items():
            team = base.copy()
            old = held[k]
            for j,u in zip(sorted(old-base),sorted(base-old)):
                origin = history[j]
                if k=='C':
                    samples = []
                    for prev in memory.get(j,[]):
                        if not {j,u}<=prev.fresh:
                            continue
                        left,right = d['hour_o'][prev.day,0,[j,u]]
                        if math.isfinite(left) and math.isfinite(right):
                            samples.append(math.log(left/prev.close[j])-math.log(prev.close[u]/right))
                    if not samples:
                        continue
                    proof[k][p.day,j] = len(samples)
                    reject = round(statistics.median(samples),12)<0
                else:
                    if u not in origin.fresh&p.fresh:
                        continue
                    gain = math.log(p.close[u]/origin.close[u])
                    if k=='B':
                        if episodes.get(j) is None:
                            continue
                        bound = episodes[j]
                        proof[k][p.day,j] = 1
                    elif k=='A':
                        if j not in p.fresh:
                            continue
                        prices = [d['c'][t,j] for t in range(origin.day-1,p.day)
                                  if d['fresh'][t,j]]
                        bound = math.log(max(prices)/p.close[j])
                    else:
                        bound = 0 if k=='D' else .001
                    reject = round(gain,12)<=round(bound,12)
                if reject:
                    team.remove(u)
                    team.add(j)
                    if k in 'BC':
                        proof['ban'+k][p.day,j] += 1
            for j in old-team:
                origin = history.pop(j)
                if k=='B':
                    episodes[j] = max(0,-math.log(p.close[j]/origin.close[j])) if (
                        j in p.fresh&origin.fresh) else None
            for j in team-old:
                history[j] = p
            out[k] = team
        for j in base-held['H']:
            memory.setdefault(j,[]).append(p)
        return out
    r,m = check(d,'ABCDE',choose)
    return r,m,proof


def schedule(d):
    return collect(d)[:2]
