"""Diagnostic support, common cohorts and false-positive checks for C128."""
from bisect import bisect_left
from collections import defaultdict
from math import fsum
from analiz124_effects_check import EPS, pair, primary, require, support

REFS = {'S5-1':['REF118-S5','LOSS-S5'],
        'S5-2':['REF118-S5','REVERSE-S5','NEUTRAL-S5'],
        'S6-1':['REF118-S6','ALL-S6','BROAD-S6']}


def check_history(data):
    past = data['REF118-S5']['prior']
    dates = defaultdict(set)
    for t,d in past:
        dates[t].add(d)
    common = {}
    for key in ('S5-2','REVERSE-S5','NEUTRAL-S5'):
        for (t,u,d),(day,a,b,_) in data[key]['edges'].items():
            if (t,u) not in common:
                common[t,u] = sorted(dates[t]&dates[u])
            days = common[t,u]
            j = bisect_left(days,d)
            expect = days[j-1] if j else None
            require(day==expect and (a,b)==(past.get((t,day),0),past.get((u,day),0)),'prior mismatch')


def s5(a,b,control):
    together = a['evening'].keys() & b['evening'].keys()
    different = {k for k in together if
        (a['evening'][k] in ('loss','conflict') and k in b['fills']) or
        (b['evening'][k] in ('loss','conflict') and k in a['fills'])}
    if control=='LOSS-S5':
        return {k for k in different if k in a['fills'] and b['evening'][k]=='loss'
                and a['memory'][k] is not None and b['memory'][k] is not None}
    if control!='REF118-S5':
        opposite = set()
        for edge in a['edges'].keys() & b['edges'].keys():
            t,u,d = edge
            x,y = a['edges'][edge][-1],b['edges'][edge][-1]
            if x and y and x!=y:
                opposite.update(((t,d),(u,d)))
        different &= opposite
    return different


def s6(a,b,control):
    def available(book):
        t,_ = k
        sold = book['closed'].get(k)
        return at not in book['occupied'][t] and (sold is None or sold>at)
    def stamp(book):
        fill = book['fills'].get(k)
        return fill[1] if fill and fill[0]=='d' else None
    diff,both,narrow = set(),set(),set()
    if control!='REF118-S6':
        require(a['first']==b['first'],'different first source')
    for k,(at,group) in a['first'].items():
        if not (available(a) and available(b)):
            continue
        x,y = stamp(a),stamp(b)
        if x!=y:
            diff.add(k)
            if x is not None and y is not None:
                both.add(k)
            if len(group)<=8 and y is not None:
                narrow.add(k)
    result = {control:diff}
    if control=='BROAD-S6':
        result['BOTH'] = both
    if control=='ALL-S6':
        result['NARROW'] = narrow
    return result


def partition(a,b,direct,totals):
    cells = defaultdict(list)
    for k in a.keys()|b.keys():
        x,y = a.get(k),b.get(k)
        if x and y:
            relation = 'same' if x[1]==y[1] else 'diff'
        else:
            relation = 'direct' if k in direct else 'other'
        label = '/'.join([x[0] if x else '-', y[0] if y else '-',relation])
        cells[label].append([v[j] if v else 0 for j in (2,3,4,5) for v in (x,y)])
    result = {}
    for label,rows in cells.items():
        result[label] = [len(rows)]+[fsum(col) if j<6 else sum(col) for j,col in enumerate(zip(*rows))]
    for i,book in enumerate(totals):
        for j,key in enumerate(('net','K','X')):
            require(abs(fsum(v[1+i+2*j] for v in result.values())-book[key])<=EPS,'split '+key)
        require(sum(v[0] for k,v in result.items() if k.split('/')[i]!='-')==book['tr'],'split count')
    return result


def criteria(name,sets,books,data):
    refs = REFS[name]
    a = books[name]
    own = data[name]['metrics']
    rules = dict(nonempty=all(books[k]['tr']>0 for k in [name]+refs),X=a['X']>EPS,K=a['K']>EPS,
                 sync_dd=a['sync_dd']>=books[refs[0]]['sync_dd']-EPS)
    for other in refs:
        for field in ('X','K'):
            rules['vs_'+field+'_'+other] = a[field]-books[other][field]>EPS
        if name.startswith('S5') and other in ('REF118-S5','LOSS-S5'):
            m = data[other]['metrics']
            rules['dd_'+other] = own['prosadka_pct']-m['prosadka_pct']>EPS
            rules['days_'+other] = own['dolya_pribylnyh_dnej_pct']-m['dolya_pribylnyh_dnej_pct']>EPS
    if name=='S6-1':
        for j,key in enumerate(('day_net','day_K','day_X'),2):
            rules[key] = fsum(v[j] for v in data[name]['fills'].values() if v[0]=='d')>EPS
    sufficient = all(n>=limit for k,v in sets.items() if k!='SAME'
                     for n,limit in zip(support(v),(20,5,20,5)))
    return rules,sufficient,('INCONCLUSIVE' if not sufficient else 'PASS' if all(rules.values()) else 'FAIL')


def compare(books,data):
    check_history(data)
    effects,comparisons = {},{}
    for name,refs in REFS.items():
        ctrl = 'CTRL-'+name[:2]
        a = data[name]
        groups,split = {},{}
        for other in refs:
            b = data[other]
            if name=='S6-1':
                groups.update(s6(a,b,other))
            else:
                groups[other] = s5(a,b,other)
                if other=='LOSS-S5':
                    groups['SAME'] = {k for k in groups[other] if a['memory'][k]==b['memory'][k]}
            split[other] = partition(a['fills'],b['fills'],groups[other],(books[name],books[other]))
        pairs = {k:pair(a['trades'],data[k]['trades']) for k in refs+[ctrl]}
        tests,enough,status = criteria(name,groups,books,data)
        gates = primary(a['metrics'],data[ctrl]['metrics'],name[:2])
        comparisons[name] = dict(pairs=pairs,primary=gates,economic=tests,supported=enough,
                                 eligible=all(gates.values()) and status=='PASS',status=status)
        effects[name] = dict(support={k:sorted([t,str(d.date())] for t,d in v) for k,v in groups.items()},
                             split=split)
    return effects,comparisons
