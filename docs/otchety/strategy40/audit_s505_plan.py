"""Validate row ceilings and physical reservation for the artificial S5-05 load."""
import re
import sys

from audit_c131 import HERE, demand, lines, read
from audit_s505 import ARMS, BOOKS, ROLES, PINS, GIB, SOURCE

FORECAST = '65383679ace59a3a4ab9d5641038be6642fbc1526bca01b8f7c03bdd7e57cb74'


def limits():
    from audit_s503 import limits as previous
    templates = previous()
    r = templates['Q','opportunity']
    expected = {}
    for name in BOOKS:
        ref = name in BOOKS[:2]
        family = name if ref else 'E_Q' if name.startswith('E_') else 'Q'
        rows = {k:n for (b,k),n in templates.items() if b==family}
        if not ref:
            count = r*(2 if name in ARMS else 3)
            rows.update(trades=count,cash=count,requests=count,best5_ranking=count,
                        best5_selected=(count+19)//20,transitions=2*count)
        expected.update({(name,k):v for k,v in rows.items()})
    return expected


def estimate():
    expected = limits()
    log=lines(read(SOURCE/'estimate01.jsonl',FORECAST))
    demand([r['event'] for r in log]==['START','SCHEMA','MEASURED','SCHEMA','MEASURED','OVER_LIMIT']
           and not any(r['calls'] for r in log),'sequence')
    start=log[0]
    demand(start['source']==PINS['matrix'] and start['limit']==GIB,'scope')
    for file,pin in start['code'].items():
        read(HERE/'S5'/file,pin)
    demand((start['safety'],start['service'])==(294912,16777216),'overhead')
    for i,role in enumerate(ROLES):
        desc,measured=log[1+2*i:3+2*i]
        items=measured['items']
        demand(desc['role']==measured['role']==role and
               len(items)==len(expected)==288 and sum(expected.values())==desc['rows']==205750240,
               'shape')
        demand({(r['name'],r['kind']):r['rows'] for r in items}==expected and
               [[k,b,n] for k,b,n,_ in desc['specs']]==[[r['name'],r['kind'],r['rows']] for r in items],
               'calendar')
        unit=desc['block']
        demand(unit>0 and all(t['size']>0 and t['charge']==(1+(t['size']-1)//unit)*unit+16384 and
                   re.fullmatch('[a-f0-9]{64}',t['sha']) for t in items),'quota')
        charged=sum(t['charge'] for t in items)+start['safety']+start['service']
        demand(charged==measured['charge']==log[-1]['charges'][i]<2*GIB,'reserved space')
        demand((charged>GIB)==(role=='independent'),'original limit')
        demand(sum(t['charge'] for t in items if t['kind']=='requests')==244068352,'requests')
        print(role,len(items),desc['rows'],charged,GIB-charged,2*GIB-charged)
    return log


if __name__=='__main__':
    demand(len(sys.argv)==1,'fixed scope')
    estimate()
