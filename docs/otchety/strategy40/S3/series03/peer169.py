import numpy as np
from roles3 import add,pick,check
from component3 import records


def collect(d):
    count = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','D','E','lift')}
    streak = {}
    pending = {}
    def choose(p,held,s,initial,now):
        values,(g,u,_) = records(p,d)
        if initial:
            result = dict.fromkeys('ABCDEF',pick(p))
        else:
            result = {}
        if g is None:
            streak.clear()
            pending.clear()
            return result
        current = {'g':g,'u':u}
        def seat(key,protected):
            if protected in held[key]:
                count[key][p.day,protected] = 1
                result[key] = add(p,{protected})
            else:
                result[key] = pick(p)
        if streak:
            x,y = streak['g'][0],streak['u'][0]
            moved = {k for k in current if streak[k][0]!=current[k]}
            if moved:
                if x!=g:
                    seat('B',x if x in values and values[x][0]<0<=values[x][2] else None)
                if y!=u:
                    seat('E',y if y in values and values[y][1]<0<=values[y][2] else None)
                if len(moved)==2:
                    result['F'] = pick(p)
                elif x!=g:
                    seat('A',y)
                else:
                    seat('D',x)
                if pending:
                    if moved&pending.keys():
                        count['lift'][p.day,next(iter(pending.values()))] = 1
                        pending.clear()
                elif x!=y and len(moved)==1:
                    older = min(('g','u'),key=lambda k:streak[k][1])
                    if older in moved and streak[older][0] in held['C']:
                        pending['g' if older=='u' else 'u'] = streak[older][0]
                seat('C',next(iter(pending.values()),None))
        for name,j in current.items():
            if name not in streak or streak[name][0]!=j:
                streak[name] = (j,p.day)
        return result
    r,m = check(d,'ABCDEF',choose)
    return r,m,count


def schedule(d):
    return collect(d)[:2]
