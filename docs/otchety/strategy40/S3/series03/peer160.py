from roles3 import check,pick


def logic(p,held,m,first,now):
    if now:
        names = pick(p)
        if first:
            m.update(since=p,skip=True)
            return dict.fromkeys('ABCDEF',names)
        m.update(old=m['since'],since=p,skip=False,added=names-held['H'],path=[],seen=[])
    if m['skip']:
        return {}
    origin = m['since']
    j = origin.lead
    names = pick(origin)
    stable = names-m['added']
    t = m['path']
    if j in p.fresh:
        t.append(p.close[j])
    m['seen'].append(p.lead)
    v = dict.fromkeys('ABCDEF',names)
    if j not in m['old'].fresh or max(t)<=m['old'].close[j]:
        waiting = [a for a in origin.first if a in m['added']][:1]
        v['A'],v['D'] = names-set(waiting),stable
    if j in m['added']:
        if len(m['seen'])==1:
            v['B'],v['E'] = names-{j},stable
        elif m['seen'][1]!=j:
            sub = [a for a in origin.first[3:] if a in origin.passed][:1]
            v['B'] = v['E'] = (names-{j})|set(sub)
    fall = next((i for i in range(1,len(t)) if t[i-1]>t[i]),None)
    if fall is None or max(t[fall:])<t[fall-1]:
        v['C'],v['F'] = stable|({j}&names),stable
    return {k:w for k,w in v.items() if now or w!=held[k]}


def schedule(d):
    return check(d,'ABCDEF',logic)
