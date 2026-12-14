"""Compare sealed indices and publish coverage without financial calculations."""
from pathlib import Path
import hashlib
import json
import re
from collections import Counter

STATE = Path(__file__).resolve().parents[1]/'state'


def sealed(role):
    root = STATE/('revision_index_'+role+'_02')
    log = [json.loads(row) for row in (root/'journal.jsonl').read_text().splitlines()]
    signals = [v['status'] for v in log if v['status']!='READ']
    if signals!=['START','SUCCESS']:
        raise ValueError('terminal status')
    raw = (root/'index.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=log[-1].get('sha256',log[-1].get('index_sha256')):
        raise ValueError('index hash')
    return json.loads(raw)


def merged(data):
    sums = {}
    for key,v in data['registry'].items():
        sums[key] = v+[0,0,0,0]
    for name,v in data['csv'].items():
        m = re.fullmatch(r'prosmotry_c(\d+).*_(S[56])\.csv',name)
        key = '/'.join(m.groups()) if m else 'extra/'+name[-6:-4]
        agg = sums.setdefault(key,[0]*6)
        if v is not None:
            agg[2] += v[1]
            agg[3] += v[2]
            agg[4] += 1
        else:
            agg[5] += 1
    return sums


def report(sums):
    rows = ['# Покрытие индекса Д-212','','R до конца 2021. Р — реестр, Ж — журналы, в каждой паре',
            'все записи и записи с конечной четвёркой. Ф — число файлов',
            'журналов с принятой схемой и число исключённых. Точка',
            'означает отсутствие источника в этом индексе. Суммировать',
            'реестр и журнал как разные испытания нельзя. Пустое поле',
            'журнала не доказывает провал. Подробности и SHA в',
            '[индексе](../state/revision_index_author_02/index.json).','',
            'Круг | S5 Р | S5 Ж | Ф | S6 Р | S6 Ж | Ф','---|---|---|---|---|---|---']
    for n in [*range(1,130),'extra']:
        row = [str(n)]
        for s in ('S5','S6'):
            x = sums.get(f'{n}/{s}',[0]*6)
            for i in [0,2,4]:
                row.append(f'{x[i]}/{x[i+1]}' if x[i]+x[i+1] else '·')
        rows.append('|'.join(row))
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    a,b = sealed('author'),sealed('check')
    if a!=b:
        raise ValueError('Different fields '+str([k for k in a if b.get(k)!=a[k]]))
    sums = merged(a)
    for s in ('S5','S6'):
        print(s,[sum(v[i] for k,v in sums.items() if k.endswith(s)) for i in range(6)])
    print('quarantine',a['malformed'],'unreadable',a['unreadable'])
    print('outside',[k for k in sums if k.split('/')[0] not in {str(i) for i in range(1,130)}|{'extra'}])
    with (STATE.parent/'krugi/revision_index.md').open('x') as out:
        out.write(report(sums))
