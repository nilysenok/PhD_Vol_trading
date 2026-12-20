from roles3 import check,add,pick


def logic(p,held,m,first,now):
    if not first:
        group = [v for v in p.first if v in p.passed]
        if group and sum(p.x[t]==p.x[group[0]] for t in group)==1:
            m['wins'].add(group[0])
    if not now:
        return {}
    roster = [j if j in p.passed else None for j in p.first[:3]]
    target = pick(p)
    if first:
        m.update(team=roster+[None]*(3-len(roster)),turns=0,old=[])
        out = dict.fromkeys('ABDE',target)
    else:
        i = m['turns']%3
        wanted = roster[i] if i<len(roster) else None
        if wanted is None or wanted not in m['team']:
            m['team'][i] = wanted
        out = dict(A=set(m['team'])-{None},B=add(p,held['B']&m['wins']),
                   E=target if m['turns']%2 else held['E'])
        names = [j for j in p.first if j in held['D']]+sorted(held['D']-set(p.first))
        out['D'] = add(p,names[:2],min(3,len(names)+1))
        m['turns'] += 1
    m['wins'] = set()
    if len(m['old'])<2 or any(j in target-held['C'] for j in m['old'][1:]):
        m['old'] = [j for j in roster if j is not None]
        out['C'] = target
    else:
        out['C'] = add(p,{m['old'][0]})
    return out


def schedule(d):
    return check(d,'ABCDE',logic)
