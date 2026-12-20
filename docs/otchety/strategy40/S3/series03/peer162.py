from roles3 import check,add,pick


def logic(p,held,m,first,now):
    if first:
        m.update(guard={})
    guard = m['guard']
    if 'A' in guard and guard['A'] in m['active']-p.active:
        del guard['A']
    m['active'] = p.active
    if 'B' in guard and guard['B'] in p.fresh:
        j = guard['B']
        base = m['source']
        for r in m['others']&p.fresh:
            if p.close[r]/base[r]>p.close[j]/base[j]:
                del guard['B']
                break
    if not now:
        return {}
    new = pick(p)
    before = held['H']
    overlap = before&new
    result = {'C':new}
    if len(before)==3 and len(new)==3 and len(overlap)==1:
        old = m['prior']
        j = next(iter(overlap))
        guard.clear()
        guard.update(A=j,D=j)
        both = {old.lead,p.lead}
        if len(both)==2 and both<=p.fresh:
            m.update(source=p.close,others=both)
            guard['B'] = j
        if not before<=(old.fresh&p.fresh) or not all(
                p.close[j]/old.close[j]>=p.close[v]/old.close[v] for v in before-{j}):
            result['C'] = pick(p,set(p.first)-{j})
    for k in 'ABD':
        result[k] = add(p,{guard[k]}) if k in guard else new
    m['prior'] = p
    return result


def schedule(d):
    return check(d,'ABCD',logic)
