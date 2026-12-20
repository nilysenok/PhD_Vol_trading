"""Secondary movements and capital effects after day/night separation."""
from .charges import FIELDS,PART
from .ledger import PATHS,REQUIRED,ADDED,numeric
from .decisions import natural
from itertools import product

METRICS=(*FIELDS,'move','gross','K1','K5','K10')


def indexed(table):
    assert set(table)==set(product(PATHS,PART))
    for k,item in table.items():
        n=natural(item['buys'])
        assert natural(item['h5'])==min(n,max(1,round(n*.05)))


def need(row,check):
    n=natural(row['buys'])
    sides=natural(row['sides'])
    paid,fund,prior,night,balance=[numeric(row[k]) for k in ('paid','funding','carried','night','balance')]
    if n:
        x=numeric(row['target'])
        check.close(x,(paid+fund-prior-night)*170000/n,10000)
        check.close(numeric(row['gap']),x-numeric(row['unit']),10000)
    else:
        assert row['target']==row['unit']==row['gap']==''
    if sides:
        check.close(numeric(row['breakeven']),(balance+paid)*170000/sides,10000)
    else:
        assert not row['breakeven']


def fixed(row):
    pos=row['fixed_X']
    if row['status']=='conditional':
        assert numeric(pos)>=0
    else:
        assert not pos
    for quantity in ['gross','fee','rf','net','xs']:
        a,b,c=[numeric(row[quantity+'_'+suffix]) for suffix in ('entry','financial','carry')]
        yield quantity,a,b,c


def by_part(left,right,total,check):
    for k in METRICS[:-3]:
        check.money(numeric(total[k]),numeric(left[k])+numeric(right[k]))


def comparison(books,index,check):
    assert set(index)=={(k,v,p,metric) for k,v in REQUIRED+ADDED for p,metric in product(PART,METRICS)}
    for (a,b,p,k),r in index.items():
        x,y=[numeric(books[z,p][k]) for z in (a,b)]
        check.money(numeric(r['delta']),x-y)
        inc,lost,common=[numeric(r[f]) for f in ('added','lost','common')]
        check.money(inc-lost+common,numeric(r['delta']))


def limit(row,check):
    net,gross,rf,u,fee,xs=[numeric(row[k]) for k in ('net','gross','rf','u','fee','xs')]
    assert u>=0
    check.close(gross,net+fee,17)
    check.close(xs,net-rf,17)
    check.close(u*numeric('0.0005'),fee,17)
    if u:
        check.close(numeric(row['limit'])*u,xs+fee,17)
    else:
        assert row['limit']==''
