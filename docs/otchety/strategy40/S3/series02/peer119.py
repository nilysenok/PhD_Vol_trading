"""Day-by-day independent scheduling and decision checks from a second K1 replay."""
import numpy as np
import peer70


def plan(f,g):
    k = g['k']
    occupied = peer70.execute(g['o'],k,g['right'],g['month'],1,1,False)['held']
    states = k.copy()
    seats = {name:g['right'].copy() for name in 'ABCH'}
    log = []
    earlier = []
    reserve = None
    for d in np.flatnonzero(f.row):
        t = 9*d
        if f.reset[d]:
            left = [j for j in range(17) if f.seat[d-1,j] and not f.seat[d,j] and not occupied[t-1,j]]
            new = [j for j in range(17) if f.seat[d,j] and not f.seat[d-1,j] and not occupied[t-1,j]
                   and reserve!=j and (len(earlier)<2 or not f.seat[earlier[-2],j])]
            earlier.append(d)
            pending = {j:(i,None,False,o) for o,(i,j) in enumerate(zip(left,new))}
            restored = {}
            order = sorted(range(17),key=lambda j:-f.hh[d-1,j])
            possible = [j for j in order[3:] if f.passed[d-1,j] and not f.seat[d,j] and
                        not f.seat[d-1,j] and np.isfinite(f.hh[d-1,j])]
            reserve = possible[0] if possible else None
        for j,(i,when,failed,number) in list(pending.items()):
            if when is not None and d==when//9+2:
                del pending[j]
                log.append((when,i,j,t,int(failed)))
                if not failed:
                    continue
                choices = {}
                if not k[earlier[-1]*9-1:when+1,j].all():
                    choices['A'] = i
                if number==0 and reserve is not None and when>0 and k[when-1:t,reserve].all():
                    choices['B'] = reserve
                prior = np.flatnonzero(np.isfinite(g['o'][:earlier[-1]*9,i]))
                valid = np.flatnonzero(np.isfinite(g['o'][:t,i]))
                if len(prior)>=45 and g['c'][valid[-1],i]>=min(g['l'][prior[-45:],i]):
                    choices['C'] = i
                restored[j] = choices
            else:
                states[t:t+9,j] = False
                for u in range(t,t+9):
                    if not np.isfinite(g['o'][u,j]):
                        continue
                    if when is None and k[u,j]:
                        when = u
                    if when is not None and (not k[u,j] or g['c'][u,j]<g['l'][when,j]):
                        failed = True
                pending[j] = i,when,failed,number
        for j,changes in restored.items():
            for key,who in changes.items():
                seats[key][t:t+9,j] = False
                seats[key][t:t+9,who] = True
    return seats,states,np.array(log,int).reshape(-1,5)
