"""C130 direct divergences by direction, independent gates and pair decomposition."""
from collections import defaultdict
from math import fsum

from analiz124_effects_check import EPS, pair, primary, require, support

REFS = {
    'S5-1': 'HOME-S5 PRICE-S5 SIZE-S5 TOTAL-S5 REF118-S5'.split(),
    'S6-1': 'UP-S6 ORDER-S6 BIG-S6 COUNT-S6 REF118-S6'.split(),
    'S6-2': 'DISCOUNT-S6 MAJ-S6 REF118-S6'.split()
}
NESTED = {'HOME-S5','PRICE-S5','SIZE-S5','UP-S6','ORDER-S6','DISCOUNT-S6'}


def direct(a,b,control):
    groups = {}
    both_busy = a['busy']|b['busy']
    if control in NESTED:
        require(a['signal']<=b['signal'],'nesting')
    else:
        groups[control+'/a'] = a['new']-b['signal']-both_busy
    if control!='REF118-S6':
        groups[control+'/b'] = b['new']-a['signal']-both_busy
    return groups


def partition(a,b,changed,totals):
    cells = defaultdict(list)
    for k in a.keys()|b.keys():
        x,y = a.get(k),b.get(k)
        relation = 'direct' if k in changed else 'other'
        if x and y and x[1]==y[1]:
            require(k not in changed,'equal time cannot be direct')
            relation = 'same'
        label = '/'.join([x[0] if x else '-', y[0] if y else '-',relation])
        cells[label].append([v[j] if v else 0 for j in (2,3,4,5) for v in (x,y)])
    result = {}
    for label,rows in cells.items():
        result[label] = [len(rows)]+[fsum(col) if j<6 else sum(col) for j,col in enumerate(zip(*rows))]
    for i,book in enumerate(totals):
        for j,key in enumerate(('net','K','X')):
            require(abs(fsum(v[1+i+2*j] for v in result.values())-book[key])<=EPS,'split '+key)
        require(sum(v[0] for k,v in result.items() if k.split('/')[i]!='-')==book['tr'],'split count')
    require(sum(v[0] for k,v in result.items() if k.endswith('/direct'))==len(changed),'direct count')
    return result


def day(data):
    rows = [v for v in data['fills'].values() if v[0]=='d']
    return dict(n=len(rows),net=fsum(x[2] for x in rows),K=fsum(x[3] for x in rows),X=fsum(x[4] for x in rows))


def criteria(name,sets,books,data):
    refs = REFS[name]
    a = books[name]
    own = data[name]['metrics']
    rules = dict(nonempty=all(books[k]['tr']>0 for k in [name]+refs),X=a['X']>EPS,K=a['K']>EPS,
                 sync_dd=a['sync_dd']>=books['REF118-'+name[:2]]['sync_dd']-EPS)
    if name.startswith('S6'):
        x = day(data[name])
        for key in ('net','X','K'):
            rules['day_'+key] = x[key]>EPS
    for other in refs:
        for field in ('X','K'):
            rules['vs_'+field+'_'+other] = a[field]-books[other][field]>EPS
        m = data[other]['metrics']
        if other in ('REF118-S5','HOME-S5'):
            rules['dd_'+other] = own['prosadka_pct']-m['prosadka_pct']>EPS
            rules['days_'+other] = own['dolya_pribylnyh_dnej_pct']-m['dolya_pribylnyh_dnej_pct']>EPS
        if other=='DISCOUNT-S6':
            rules['dd_'+other] = own['prosadka_pct']-m['prosadka_pct']>=-EPS
        if name.startswith('S6') and other!='REF118-S6':
            y = day(data[other])
            rules['day_nonempty_'+other] = y['n']>0
            for key in ('X','K'):
                rules['day_vs_'+key+'_'+other] = x[key]-y[key]>EPS
    sufficient = all(n>=limit for v in sets.values() for n,limit in zip(support(v),(20,5,20,5)))
    return rules,sufficient,('INCONCLUSIVE' if not sufficient else 'PASS' if all(rules.values()) else 'FAIL')


def compare(books,data):
    effects,comparisons = {},{}
    for name,refs in REFS.items():
        ctrl = 'CTRL-'+name[:2]
        a = data[name]
        groups,split = dict(SELF=a['new']),{}
        for other in refs:
            b = data[other]
            if name.startswith('S6'):
                require(a['evening']==b['evening'],'evening source drift')
            pop = direct(a,b,other)
            groups.update(pop)
            split[other] = partition(a['fills'],b['fills'],set().union(*pop.values()),(books[name],books[other]))
        pairs = {k:pair(a['trades'],data[k]['trades']) for k in refs+[ctrl]}
        tests,enough,status = criteria(name,groups,books,data)
        gates = primary(a['metrics'],data[ctrl]['metrics'],name[:2])
        comparisons[name] = dict(pairs=pairs,primary=gates,economic=tests,supported=enough,
                                 eligible=all(gates.values()) and status=='PASS',status=status)
        effects[name] = dict(support={k:sorted([t,str(d.date())] for t,d in v) for k,v in groups.items()},
                             split=split)
    return effects,comparisons
