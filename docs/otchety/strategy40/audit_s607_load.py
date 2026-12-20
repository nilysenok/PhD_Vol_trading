"""Recheck the sealed synthetic S6-07 crash tests without running any trading code."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read, unique

from audit_s607_plan import SOURCE, FORECAST, audit as plan_check
from audit_s605_load import METER, LIMIT, trace

PIN='6828b82d13c043e83e7d759c98082477498c5637a948a46416ffad3037ff1486'
PLAN='2dbb89d86842d46d8a874b90aa1e06c603a89fe5ceb29e7252ad09107ce47c69'


def verify():
    log=lines(read(SOURCE/'crash01.jsonl',PIN))
    demand([r['event'] for r in log]==['START','FIT','ROOT']+
           ['LOAD_START','CRASH','RECOVERED']*2+['PASS'],'crash test')
    start=log[0]
    demand(start['calls']==0 and start['forecast']==FORECAST and
           start['limit']==start['reserve']==LIMIT and start['additional']==LIMIT,'scope')
    read(SOURCE/'quota_s607.py',start['runner'])
    read(HERE/'S6_BUDGET07.md',start['decision'])
    with redirect_stdout(StringIO()):
        signed=lines(read(HERE/'s607_plan_01.jsonl',PLAN))
        demand(signed[-1]['event']=='PASS' and signed[-1]['verified']==1096,'plan receipt')
        def check(event,**items):
            marker=next(t for t in signed if t.get('role')==items['role'])
            demand(event==marker['event'] and all(marker[k]==v for k,v in items.items()),'replay')
        forecasts=plan_check(check)
    read(SOURCE.parent/'conflict/meter_s605.py',METER)
    demand(log[1]['charges']==[r['reserved'] for r in forecasts[4:8:3]]
           and log[1]['under']==LIMIT,'forecast reuse')
    demand([r['event'] for r in forecasts]==['START','PINS']+['SCHEMA','STRINGS','FORECAST']*2+['FIT'],'plan')
    root=Path(log[2]['path'])
    demand(root.parent==BASE and root.name.startswith('s607-load01-') and
           str(root)==log[-1]['retained'] and root.resolve()==root,'location')
    identities=set()
    result={}
    for i,role in enumerate(('author','independent')):
        plan=forecasts[4+3*i]
        begin,crash,after=log[3+3*i:6+3*i]
        demand(all(r['role']==role for r in (plan,begin,crash,after)),'role')
        folder=root/role
        seal=json.loads(read(root/(role+'.json')),object_pairs_hook=unique)
        demand(seal==crash['seal'] and crash['code']==73 and crash['probe'] and
               after['duplicate_rejected'] and after['prefix']==seal['prefix'],'recovery')
        demand(max(after['estimated'],after['observed'])==after['charged']==LIMIT-after['remaining']
               and after['remaining']>=0 and seal['pending']==(2-i)*LIMIT and
               seal['free']>=LIMIT+seal['pending'],'budget')
        ledger=trace(seal,548)
        demand(after['observed']>=seal['observed'] and after['estimated']>=seal['estimate'] and
               after['logical']==seal['logical'],'post-recovery accounting')
        demand(read(folder/'probe.bin')==read(folder/'clone.bin')==bytes(range(256))*256,'clone')
        selected=folder/'selected'
        event,=lines(read(selected/'lifecycle.jsonl'))
        demand(event==seal['start']==json.loads(read(selected/'START.json')) and
               event['status']=='START' and event['provenance_sha256']==FORECAST
               and event['role']==role and event['name']=='LOAD','origin')
        packet=read(folder/'emergency.bin')
        demand(len(packet)==262144 and sha256(packet).hexdigest()==after['proof'] and
               sha256(packet[:-64]).hexdigest().encode()==packet[-64:],'emergency record')
        size=int.from_bytes(packet[:8],'big')
        demand(0<size<=len(packet)-72 and not any(packet[8+size:-64]),'record size')
        terminal=json.loads(packet[8:8+size],object_pairs_hook=unique)['event']
        demand(terminal==after['terminal'] and terminal['status']=='INTERRUPTED' and
               all(terminal[k]==event[k] for k in ('attempt_id','run_id','role','provenance_sha256')),
               'interruption')
        entries=plan['entries']
        demand(len(entries)==len({r['key'] for r in entries})==548 and
               len(list(selected.glob('*.parquet')))==548,'inventory')
        demand(sum(x['rows'] for x in entries)==plan['rows'] and
               sum(x['charge'] for x in entries)+plan['service']+plan['margin']==plan['reserved']<=LIMIT and
               sum(x['full'] for x in entries)+plan['service']+plan['margin']==plan['without_clone']>LIMIT,
               'storage projection')
        rows=0
        for j,item in enumerate(entries):
            base=item['clone']
            if base is not None:
                demand(0<=base<j and (item['key'].endswith('/positions') or
                       entries[base]['sha']==item['sha']),'reference')
            path=selected/f'{j:03}.parquet'
            demand(path.stat().st_nlink==1,'hard link')
            identities.add(path.stat().st_ino)
            demand(len(read(path,item['sha']))==item['logical'],'logical bytes')
            actual=pq.read_metadata(path).num_rows
            demand(actual==item['rows'],'table length')
            rows+=actual
        demand(rows==plan['rows']==238173614 and len(identities)==548*(i+1),'whole role')
        result[role]=dict(rows=rows,files=len(entries),charged=after['charged'],
                          remaining=after['remaining'],status=terminal['status'],**ledger)
    return result


def audit(path):
    from datetime import datetime, timezone
    import os
    import re
    demand(re.fullmatch('s607_load_[0-9]{2}[.]jsonl',path),'name')
    with (HERE/path).open('x') as out:
        def emit(event,**items):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **items),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',source=PIN,forecast=FORECAST,plan=PLAN,
             code={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),
                     HERE/'audit_s605_load.py',HERE/'audit_s607_plan.py')})
        try:
            result=verify()
        except BaseException as e:
            emit('ERROR',detail=str(e)[:200])
            raise
        emit('PASS',roles=result)
        return result


if __name__=='__main__':
    import sys
    print(json.dumps(audit(sys.argv[1]),sort_keys=True))
