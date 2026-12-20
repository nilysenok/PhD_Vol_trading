"""Audit only the S5-07 synthetic placement. No market data or trade calls."""
from datetime import datetime, timezone
import json
import os
import re
import sys
from audit_s507_plan import (BASE, HERE, ROLES, GIB, METHOD, PINS, ORIGIN as SOURCE,
                             FORECAST, estimate, demand, lines, read, digest)
from audit_s506_disk import HOLD, MIB, C131, contents, meters

BUDGET='04297c9f6c4d924d23c584bb2f6f7686b680ebfac37bf0bc265974801e597fb5'
PLAN='96491149f372e48651c8f8c0edcf9ab3130fdcad86ba709dd832ca9639b2aff7'
VOLUME='placement507_01'
PLACEMENT='8310fea3d86b0f02accd43740db93ed5c6de66927d24223cec167143cefbd4dc'


def audit(pin,log):
    demand(pin==PLACEMENT,'placement SHA')
    events=lines(read(SOURCE/'place01.jsonl',pin))
    demand([r['event'] for r in events]==['START']+['ROLE_START','ROLE_END']*2+['SUCCESS']
           and not any(r['calls'] for r in events),'placement sequence')
    start=events[0]
    demand(start['act']==BUDGET and start['pin']==FORECAST and start['method']==METHOD and
           start['sources']=={k+'_01':PINS[k] for k in ('matrix','positive')} and start['budget']==C131 and start['name']==VOLUME,'pins')
    demand(start['limit']==GIB and start['reserve']==HOLD and start['free']>HOLD+2*GIB+16*MIB
           and events[-1]['free']>=HOLD,'limits')
    read(HERE/'S5_BUDGET07.md',BUDGET)
    read(HERE.parents[3]/'PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi/c131_budget.py',C131)
    signed=lines(read(HERE/'s507_plan_01.jsonl',PLAN))
    demand(signed[-1]['event']=='PASS' and signed[-1]['verified']==1152,'plan receipt')
    def check(event,**values):
        entry=next(r for r in signed if r.get('role')==values['role'])
        demand(event==entry['event'] and all(entry[k]==v for k,v in values.items()),'plan recheck')
    plan=estimate(check)
    additions={'s507/'+f for f in ('place.py','test_place_s507.py','PLACE.md')}
    demand(set(start['code'])==set(plan[0]['code'])|additions and
           plan[0]['code'].items()<=start['code'].items(),'code list')
    for k,h in start['code'].items():
        read(SOURCE.parent/k,h)
    demand({p.name for p in (BASE/VOLUME).iterdir()}==set(ROLES),'role folders')
    for i,role in enumerate(ROLES):
        begin,end=events[1+2*i:3+2*i]
        desc,measured=plan[1+2*i:3+2*i]
        items=measured['items']
        margin=meters(begin,end,items,role)
        allocated=contents(BASE/VOLUME/role,desc['specs'],items,end)
        log('ROLE',role=role,files=end['count'],allocated=allocated,readings=len(end['readings']),
            observed=end['measured'],charged=end['charged'],remaining=margin)


def run(name):
    demand(re.fullmatch('s507_disk_[0-9]{2}[.]jsonl',name),'name')
    with (HERE/name).open('x') as out:
        def entry(event,**values):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **values),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        entry('START',inputs=[PLAN,FORECAST,BUDGET,PLACEMENT],code={n:digest(read(HERE/n))
              for n in ('audit_s507_disk.py','audit_s506_disk.py','audit_s507_plan.py')})
        try:
            audit(PLACEMENT,entry)
        except BaseException as e:
            entry('STOP',error=repr(e)[:160])
            raise
        entry('PASS',verified=576)


if __name__=='__main__':
    run(sys.argv[1])
