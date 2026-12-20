"""Independently verify the 397 S6-05 payloads per side. No historical inputs."""
from collections import Counter
import re

from audit_s604_plan import CAP, FULL, STD, RK, UNIT, META, bounds as previous
from audit_s605 import HERE, BASE, CASES, KEYS, demand, lines, read

SOURCE = HERE / 'S6/conflict'
FORECAST = 'e01d5ed7f41004e7b551e4aadbcd15653f413bb5b0ca5dc33c228e1fbe97870b'
PRIOR = 'bb53134bb1941b3f49d2f2c5d7258a56ff696cc8335e0e11986293e4966bdce3'


def bounds():
    for key,n in previous():
        if key.startswith(('source/','CTRL/','REF/')):
            yield key,n
        if key.startswith('A/') and not key.endswith('/campaigns'):
            for path in KEYS[2:]:
                yield path+key[1:],n
    for name,n in dict(rights=RK,panels=18*43452,support=28*16*2+24+28,
                       ranks=2*18*RK,holds=18*RK).items():
        yield 'review//'+name,n


def verify():
    events = lines(read(SOURCE/'forecast01.jsonl',FORECAST))
    demand([r['event'] for r in events]==['START','FORECAST','FORECAST','FIT'],'status')
    start = events[0]
    demand(start['calls']==0 and start['matrix']==CASES['matrix'] and
           start['limit']==start['reserve']==CAP and start['full']==FULL and start['standard']==STD,
           'scope')
    inputs=start['inputs']
    baseline=lines(read(SOURCE.parent/'forecast01.jsonl',PRIOR))[0]['inputs']
    current=lines(read(BASE/'S605_matrix_01/wave.jsonl',CASES['matrix']))[0]['code']
    demand(inputs['inherited']==baseline and inputs['basic']==current,'inherited bounds')
    demand(set(inputs['local'])=={'VECTOR.md','load_s6.py','forecast01.jsonl','DECISION.md',
                                 'LIMITS.md','load_s605.py','TRIALS.md','pair_audit_s605.py'},'files')
    for key,pin in inputs['local'].items():
        name={'VECTOR.md':'../balance/VECTOR.md','load_s6.py':'../load_s6.py',
              'forecast01.jsonl':'../forecast01.jsonl'}.get(key,key)
        read((SOURCE/name).resolve(),pin)
    expected=dict(bounds())
    rows=Counter()
    for key,n in expected.items():
        path=key.split('/')[0]
        rows['new' if path in KEYS[2:] else path]+=n
    demand(len(expected)==397 and rows==dict(source=14527833,CTRL=24722226,REF=12050659,
           new=128322443,review=2490394) and sum(rows.values())==182113555,'bounds')
    for role, item in zip(('author','independent'), events[1:3]):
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
