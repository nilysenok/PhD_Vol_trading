from roles3 import check,pick


def logic(p,held,m,first,now):
    out = {}
    if now:
        U = m.get('last',set())
        V = held['H']
        W = pick(p)
        back = (W-V)&U
        delayed = back if W==U else set()
        ties = dict(zip(sorted(U-V),sorted(V-U)))
        third = {j:ties[j] for j in back&set(ties) if U!=W}
        out.update(E=W-delayed,D=W-delayed if len(W)==3 else W,F=W-set(third))
        m.update(old=m.get('samples',[]),samples=[],last=V,rights=W,need=W-out['D'],
                 ticker=p.lead,couples=third,wait=delayed)
    for j in list(m['need']):
        past = [v.close[j] for v in m['old']+m['samples'] if j in v.fresh]
        if j in p.fresh and past and p.close[j]>max(past):
            m['need'].remove(j)
    m['samples'].append(p)
    if p.price and p.price[0]!=m['ticker']:
        m['wait'] = set()
    for j,other in list(m['couples'].items()):
        if other in p.price[1:] and other in p.pace[1:]:
            del m['couples'][j]
    for k,ban in zip('ABC',(m['need'],m['wait'],set(m['couples']))):
        names = m['rights']-ban
        if now or names!=held[k]:
            out[k] = names
    return out


def schedule(d):
    return check(d,'ABCDEF',logic)
