"""Recheck the sealed synthetic S6-03 crash tests without running any trading code."""
import json
from pathlib import Path

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read, unique

SOURCE=HERE/'S6/bounce'
PIN='a93c33af93a7ae605e91550879f8a2b4b448ab54fe1a16b70adf2dd5bbf7b551'
FORECAST='eeccc9b9cf0b4889fa63b35b9d66d7173941d227c170b4546ce1d05c3396cb54'
LIMIT=2**31


def verify():
    log=lines(read(SOURCE/'crash01.jsonl',PIN))
    demand([r['event'] for r in log]==['START','FIT','ROOT']+
           ['LOAD_START','CRASH','RECOVERED']*2+['PASS'],'crash test')
    start=log[0]
    demand(start['calls']==0 and start['forecast']==FORECAST and
           start['limit']==start['reserve']==LIMIT,'scope')
    read(SOURCE/'quota_s603.py',start['runner'])
    read(HERE/'S6_BUDGET03.md',start['decision'])
    forecasts=lines(read(SOURCE/'forecast01.jsonl',FORECAST))
    demand([r['event'] for r in forecasts]==['START','FORECAST','FORECAST','FIT'],'plan')
    root=Path(log[2]['path'])
    demand(root.parent==BASE and root.name.startswith('s603-load01-') and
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
               and after['remaining']>=0 and seal['free']>=LIMIT+seal['pending'],'budget')
        demand(read(folder/'probe.bin')==read(folder/'clone.bin')==bytes(range(256))*256,'clone')
        selected=folder/'selected'
        event,=lines(read(selected/'lifecycle.jsonl'))
        demand(event==seal['start']==json.loads(read(selected/'START.json')) and
               event['status']=='START' and event['provenance_sha256']==FORECAST,'origin')
        packet=read(folder/'emergency.bin')
        size=int.from_bytes(packet[:8],'big')
        terminal=json.loads(packet[8:8+size],object_pairs_hook=unique)['event']
        demand(terminal==after['terminal'] and terminal['status']=='INTERRUPTED' and
               all(terminal[k]==event[k] for k in ('attempt_id','run_id','role','provenance_sha256')),
               'interruption')
        entries=plan['entries']
        demand(len(entries)==len({r['key'] for r in entries})==270 and
               len(list(selected.glob('*.parquet')))==270,'inventory')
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
        demand(rows==plan['rows']==127977054 and len(identities)==270*(i+1),'whole role')
        result[role]=dict(rows=rows,files=len(entries),charged=after['charged'],
                          remaining=after['remaining'],status=terminal['status'])
    return result


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
