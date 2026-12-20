"""Independent spell decomposition. A group can affect decisions only after its close."""
import numpy as np
import peer70


def plan(g):
    k = g['k']
    prices = g['c']
    held = peer70.execute(g['o'],k,g['right'],g['month'],1,1,False)['held']
    out = {key:np.zeros_like(k) for key in 'ABCHF'}
    n = len(k)
    spells = {}
    by_day = {}
    for j in range(17):
        change = np.diff(np.r_[0,(k[:,j]&g['right'][:,j]),0])
        for a,b in zip(np.flatnonzero(change>0),np.flatnonzero(change<0)):
            obs = a+np.flatnonzero(np.isfinite(prices[a:b,j]))
            if not len(obs):
                continue
            t = obs[0]
            out['C'][t:b,j] = True
            if (t//9+1)*9<=b:
                by_day.setdefault(t//9,[]).append((t,j))
                spells[t,j] = b
    keep = {}
    for day,group in sorted(by_day.items()):
        group.sort()
        start = (day+1)*9
        known = [who for who in group if np.isfinite(prices[start-1,who[1]])]
        leader = max(known,key=lambda who:prices[start-1,who[1]]/prices[who]) if known else None
        for number,who in enumerate(group):
            t,j = who
            end = spells[who]
            if j in keep and (~g['right'][keep[j][0]:t,j]).any():
                del keep[j]
            if len(group)==1 and j in keep and max(keep[j][1])<=day*9-1:
                del keep[j]
            if len(group)>=2 and number==len(group)-1:
                keep[j] = t,[spells[item] for item in group[:-1]]
            def admit(key,after):
                good = np.flatnonzero(np.isfinite(prices[after:end,j]))
                if len(good):
                    out[key][after+good[0]:end,j] = True
            admit('F',start)
            admit('H',start+9*int(number==1))
            if j not in keep:
                admit('B',start)
            if number!=1:
                admit('A',start)
            else:
                partner = group[0]
                z = partner[1]
                for b in range(start+9,min(end,spells[partner])+1,9):
                    if (np.isfinite(prices[b-9:b,[j,z]]).all() and held[b-9:b,[j,z]].all()
                        and prices[b-1,j]>=prices[t,j] and prices[b-1,z]>=prices[partner]):
                        admit('A',b)
                        break
            if (who==leader and len(group)>1 and end<n and g['right'][end,j]
                    and any(spells[friend]<end//9*9 for friend in group if friend!=who)):
                for q in range(end,n):
                    if k[q,j] or not g['right'][q,j] or prices[q,j]<prices[t,j]:
                        break
                    out['C'][q,j] = True
    return out
