import numpy as np
from roles3 import check,pick
from component3 import records


def collect(d):
    counts = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','try','drop')}
    names = []
    stack = []
    crossings = {}
    def choose(p,held,s,initial,now):
        values,(a,b,c) = records(p,d)
        i = p.day
        event = set('ABCDEF') if initial else set()
        if a is not None and a==b and not s.get('joined',True):
            event.add('A')
            counts['A'][i,a] = 1
        s['joined'] = a is not None and a==b
        last = stack[-1] if stack else {}
        for j in list(crossings):
            if j not in values or values[j][0]>last[j][0]:
                del crossings[j]
        if len(stack)>=2:
            for j in set(values)&set(last)&set(stack[-2]):
                if stack[-2][j][0]<last[j][0]>=values[j][0]:
                    crossings[j] = last[j][1]
        for j,before in list(crossings.items()):
            if values[j][1]>before:
                del crossings[j]
                if j==b:
                    event.add('B')
                    counts['B'][i,j] = 1
                else:
                    counts['drop'][i,j] = 1
        stack.append(values)
        if c is not None and names[-1:]!=[c]:
            if c not in names:
                names.append(c)
                event.add('C')
            else:
                counts['try'][i,c] = 1
                if names[-1] in values and min(values[c][:2])>min(values[names[-1]][:2]):
                    names.append(c)
                    event.add('C')
                    counts['C'][i,c] = 1
        for key,j in zip('EFD',(a,b,c)):
            if j is not None and s.get(key)!=j:
                s[key] = j
                event.add(key)
        return dict.fromkeys(event,pick(p))
    r,m = check(d,'ABCDEF',choose)
    return r,m,counts


def schedule(d):
    return collect(d)[:2]
