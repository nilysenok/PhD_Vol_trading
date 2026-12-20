"""Recheck the sealed synthetic S6-05 crash tests without running any trading code."""
from base64 import b64decode
from hashlib import sha256
from struct import iter_unpack
from zlib import decompress
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read, unique

from audit_s605_plan import SOURCE, FORECAST, verify as plan_check
from audit_s605_stop import verify as stopped_run

LIMIT=3*1024**3
METER='48c0b48703716fc67da6d8398bd5330bfffaff2aa1bd01f7ed467da61ff1055e'
PIN='441afdf54adab7697c2d79b1ae5cd2c0e5e656271c28c09ed3138827294c4eb1'


def trace(seal,expected):
    info=seal['trace']
    changes=list(iter_unpack('>hq',decompress(b64decode(info['encoded'],validate=True))))
    demand(info['count']==len(changes),'number of measurements')
    steps=[step for step,_ in changes]
    demand(steps[0]==-1 and steps[-1]==-2 and set(steps)==set(range(-2,expected)) and
           all(y==-2 or (x!=-2 and x<=y) for x,y in zip(steps,steps[1:])),'steps')
    demand([s for s in steps if s>=0]==[v for v in range(expected) for _ in range(3)],
           'plan and before/after points')
    floor=LIMIT+seal['pending']
    available=seal['initial']
    used=freed=0
    values=[]
    for i,(step,change) in enumerate(changes):
        used+=max(change,0)
        freed+=max(-change,0)
        values.append(dict(probe=i,step=step,change=change,observed=used,
                           before=available,after=available-change))
        available-=change
        demand(available>=floor,'reserve during write')
    demand(used==seal['observed'] and available==seal['last'] and
           freed==info['increases'] and used-freed==seal['initial']-available,'accounting')
    top=sorted(values,key=lambda row:-row['change'])[:8]
    demand(top==info['largest'],'peak changes')
    return dict(measurements=len(values),freed=freed,peak=top[0]['change'],
                peak_step=top[0]['step'],observed=used)


def verify():
    log=lines(read(SOURCE/'crash02.jsonl',PIN))
    demand([r['event'] for r in log]==['START','FIT','ROOT']+
           ['LOAD_START','CRASH','RECOVERED']*2+['PASS'],'crash test')
    start=log[0]
    demand(start['calls']==0 and start['forecast']==FORECAST and
           start['limit']==start['reserve']==LIMIT and start['additional']==2*LIMIT,'scope')
    read(SOURCE/'quota_s605_02.py',start['runner'])
    read(HERE/'S6_BUDGET05_02.md',start['decision'])
    with redirect_stdout(StringIO()):
        stopped_run()
        forecasts=plan_check()
    read(SOURCE/'meter_s605.py',METER)
    demand(log[1]['charges']==[r['reserved'] for r in forecasts[1:3]]
           and log[1]['under']==LIMIT,'forecast reuse')
    demand([r['event'] for r in forecasts]==['START','FORECAST','FORECAST','FIT'],'plan')
    root=Path(log[2]['path'])
    demand(root.parent==BASE and root.name.startswith('s605-load02-') and
           str(root)==log[-1]['retained'] and root.resolve()==root,'location')
    identities=set()
    result={}
    for i,role in enumerate(('author','independent')):
        plan=forecasts[i+1]
        begin,crash,after=log[3+3*i:6+3*i]
        demand(all(r['role']==role for r in (plan,begin,crash,after)),'role')
        folder=root/role
        seal=json.loads(read(root/(role+'.json')),object_pairs_hook=unique)
        demand(seal==crash['seal'] and crash['code']==73 and crash['probe'] and
               after['duplicate_rejected'] and after['prefix']==seal['prefix'],'recovery')
        demand(max(after['estimated'],after['observed'])==after['charged']==LIMIT-after['remaining']
               and after['remaining']>=0 and seal['pending']==(3-i)*LIMIT and
               seal['free']>=LIMIT+seal['pending'],'budget')
        ledger=trace(seal,397)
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
        demand(len(entries)==len({r['key'] for r in entries})==397 and
               len(list(selected.glob('*.parquet')))==397,'inventory')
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
            identities.add(path.stat().st_ino)
            demand(len(read(path,item['sha']))==item['logical'],'logical bytes')
            actual=pq.read_metadata(path).num_rows
            demand(actual==item['rows'],'table length')
            rows+=actual
        demand(rows==plan['rows']==182113555 and len(identities)==397*(i+1),'whole role')
        result[role]=dict(rows=rows,files=len(entries),charged=after['charged'],
                          remaining=after['remaining'],status=terminal['status'],**ledger)
    return result


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
