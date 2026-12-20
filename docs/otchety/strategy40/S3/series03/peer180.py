import numpy as np

LIVE = 'ACD'


def review(d,p,key,s,old,held,fills,why):
    if p.init or key in ('F','B','E'):
        if p.meeting:
            return set(p.base)
        return
    actual = set(np.where(held[-1])[0])
    if key=='C':
        if p.meeting:
            s['pending'] = True
        if s.get('pending'):
            missing = (old&p.base)-actual
            if not missing:
                s.clear()
                return set(p.base)
            for x in missing:
                why[x] = 3
        return
    marked = s.setdefault('marked',set())
    for y in marked.copy():
        if any(fills[-9:,y]):
            marked.remove(y)
    if 'close' in s:
        x = s.pop('close')
        if x in actual:
            marked.add(x)
        return set(p.base)
    if 'approve' in s:
        before,after = s.pop('approve')
        t = p.day-1
        if (not np.isfinite(d['hour_o'][t,d['lag']-1,before]) or any(fills[-9:,before])
                or not all(d['hour_k'][t,:,before])):
            marked.discard(before)
            return set(p.base)
        why[after] = 2
        s['close'] = after
        return old|{after}
    if p.meeting:
        if len(actual)<3 and actual<=old:
            possible = [j for j in sorted(actual) if j not in p.base|marked and
                        j in p.active and d['fresh'][p.day-1,j]]
            for y in p.first:
                if possible and y in p.base-old and y in p.active:
                    x = possible[0]
                    s['approve'] = x,y
                    marked.add(x)
                    why[x] = 1
                    return actual
        return set(p.base)


def size(g,x,key,lag):
    result = np.zeros_like(g['o'])
    tests = np.zeros_like(x['orders'])
    changes = np.r_[False,np.any(g['right'][1:]!=g['right'][:-1],axis=1)]
    for j in range(result.shape[1]):
        w = 0.
        grant = due = top = None
        first = False
        for t in range(len(result)):
            if not g['right'][t,j]:
                first = False
            elif not t or not g['right'][t-1,j]:
                grant = t
                first = grant!=9*np.flatnonzero(x['events'])[0]
            if changes[t]:
                due = None
            event = x['fills'][t,j]
            if event<0:
                w,top,due = 0.,None,None
            elif event>0:
                w = 1.
                if key=='A':
                    if x['reasons'][t//9,j]==2:
                        w = .5
                elif first:
                    u = t-lag[0]
                    if u%9!=8 or x['orders'][u,j]!=1:
                        u -= 1
                    assert x['orders'][u,j]==1 and u>=grant
                    if all(g['k'][grant-1:u+1,j]):
                        w = 2/3
                        if key=='B':
                            top = g['c'][t,j]
                first = False
            elif key=='A' and w and t%9==lag[1]-1 and x['reasons'][t//9,j]==1:
                if np.isfinite(g['o'][t,j]):
                    w = .5
            if t==due:
                if np.isfinite(g['o'][t,j]) and all(g['k'][order:t-int(t%9!=0),j]):
                    w = 1.
                due = None
            result[t,j] = w
            if top is not None:
                if not g['k'][t,j] or not g['right'][t,j]:
                    top = None
                elif event==0 and g['c'][t,j]>top:
                    tests[t,j] = 1
                    order = t
                    due = t+lag[0]+int(t%9!=8)
                    top = None
    return result,tests
