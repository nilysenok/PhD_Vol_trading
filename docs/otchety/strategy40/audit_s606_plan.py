"""Cross-check planned synthetic S606 storage using only signed logs."""
from collections import Counter
import re

from audit_s604_plan import FULL, STD, RK, UNIT, META, bounds as previous
from audit_s606 import HERE, RULES, PINS, demand, lines, read

SOURCE = HERE / 'S6/morning'
FORECAST = 'c1a5d107189c3d8b142d6fa4426f1a4f9d1a8b9d7dc0bc0761434abeed74ee6c'
SCHEMA = '80b4a5c550914b49bad91b9e1c1bb284983e2240aa294184043075334c840175'
CAP = 3 * 2**30


def bounds():
    for key,n in previous():
        if key.startswith(('source/','CTRL/','REF/')):
            yield key,n
        if key.startswith(('A/', 'E_A/')):
            for name in RULES:
                yield key.replace('A/', name+'/', 1),n
    for name,n in dict(rights=RK,panels=25*43452,support=290,charges=25*RK,
                       ranks=2*25*RK,holds=25*RK).items():
        yield 'review//'+name,n


def schema(info, role, sources, parent):
    fields = {}
    for row in sources:
        if row.get('role') == role and row['event']=='SCHEMA':
            for key, value in row['items'].items():
                fields[row['origin']+'/'+key] = value
    changes = info['resolved']
    demand(info['role']==role and info['before']!=info['after'], 'schema role')
    demand(len({(r['key'],r['name']) for r in changes})==len(changes),'duplicate field')
    observed = Counter()
    for r in changes:
        dest=fields['S606/'+r['key']]
        path=r['key'].split('/')[0]
        observed[path,r['old']]+=1
        demand(dest['rows']==0 and r['sha']==dest['sha'] and r['kind']!='null' and
               [t for name,t,_ in dest['fields'] if name==r['name']]==[r['old']], 'empty')
        if r['key']=='REF/primary/crossings':
            src='c118_sides.py' if role=='author' else 'c118_independent_source.py'
            demand(r['source']==src and r['source_sha']==parent[src], 'static')
        else:
            src='S605/'+r['key'] if path=='CTRL' else 'S606/Q/'+r['key'].split('/',1)[1]
            data=fields[src]
            demand(r['source']==src and r['source_sha']==data['sha'] and data['rows']>0 and
                   [t for name,t,_ in data['fields'] if name==r['name']]==[r['kind']], 'source')
    expected=({('CTRL','null'):17,('CTRL','double'):54,('REF','null'):42,('REF','double'):18}
              if role=='author' else {('CTRL','null'):107,('REF','null'):72})
    demand(observed==expected,'types')


def verify():
    events = lines(read(SOURCE/'forecast02.jsonl',FORECAST))
    demand([r['event'] for r in events]==['START','PINS','SCHEMA','FORECAST',
                                         'SCHEMA','FORECAST','FIT'],'status')
    start = events[0]
    demand(start['calls']==0 and start['matrix']==PINS['matrix'] and
           start['limit']==start['reserve']==start['other']==CAP and start['full']==FULL
           and start['standard']==STD, 'scope')
    pins=events[1]['inputs']
    for name,pin in pins['second'].items():
        read(SOURCE/name,pin)
    first=lines(read(SOURCE/'forecast01.jsonl',pins['second']['forecast01.jsonl']))
    demand(first[1]['inputs']==pins['parent'] and first[-1]['event']=='ERROR' and
           pins['second']['forecast_s606_02.py']==start['script'],'previous')
    sources=lines(read(SOURCE/'schemas01.jsonl',SCHEMA))
    for role,info in zip(('author','independent'), events[2:6:2]):
        schema(info, role, sources, pins['parent']['local'])
    expected=dict(bounds())
    rows=Counter()
    for key,n in expected.items():
        path=key.split('/')[0]
        rows['day' if path in RULES else 'both' if path.startswith('E_') else path]+=n
    demand(len(expected)==548 and rows==dict(source=14527833,CTRL=24722226,REF=12050659,
           day=90953052,both=91698060,review=4221832) and sum(rows.values())==238173662,'bounds')
    for role, item in zip(('author','independent'), events[3:6:2]):
        entries = item['entries']
        demand(item['role']==role and len(entries)==item['files']==len(expected)
               and {e['key']:e['rows'] for e in entries}==expected,'table limits')
        for i,e in enumerate(entries):
            size=e['logical']
            full=(size+UNIT-1)//UNIT*UNIT+META
            charge=e['charge']
            ref=e['clone']
            demand(0<size and e['full']==full and META<=charge<=full and charge%UNIT==0
                   and re.fullmatch('[a-f0-9]{64}',e['sha']),'size and hash')
            if ref is None:
                demand(charge==full,'ordinary file')
            else:
                demand(0<=ref<i,'clone source')
                parent=entries[ref]
                if e['key'].endswith('/positions'):
                    demand(parent['key'].endswith('/positions'),'position blocks')
                else:
                    demand(charge==META and parent['sha']==e['sha'] and parent['logical']==size,
                           'identical bytes')
        extra=16*1024**2+288*1024
        demand(item['service']+item['margin']==extra and
               sum(e['logical'] for e in entries)==item['logical'] and
               sum(e['clone'] is not None for e in entries)==item['clones'] and
               sum(expected.values())==item['rows'] and
               sum(e['charge'] for e in entries)+extra==item['reserved']<=CAP and
               sum(e['full'] for e in entries)+extra==item['without_clone']>CAP,'budget')
        print(role,item['rows'],item['reserved'],CAP-item['reserved'],item['without_clone'])
    return events


if __name__ == '__main__':
    verify()
