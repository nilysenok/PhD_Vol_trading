"""Validate the signed service audit and extract all affected contrasts."""
import json
import hashlib
from pathlib import Path
from paylock173 import ROOT,HERE,digest,KEYS,r
from read3 import table

SOURCE = ROOT/'01'/'journal.jsonl'
SIGNATURE = 'fe87828964c2da0537011a963bd63b49a1d7be39b68cadff7c6e1d6b469f22b7'
PRIMARY = '108A 108B 108C 116C 134A 134B 134C 135A 135B 136A 136B 136C 137A X1A 138A 138C 139A 139C 147C 171C'.split()
AUX = '76A2 76B2 76C2 108A1 108B1 108C1 134G 134J 134F 135G 138H 139H 139F'.split()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read():
    path = HERE/'logPAY173.jsonl'
    assert digest(path)==SIGNATURE==digest(SOURCE)
    bits = path.read_bytes().splitlines(keepends=True)
    first,second,*rows,last = map(json.loads,bits)
    assert first['event']=='START' and first['purpose']=='PAY173'
    assert second['event']=='PANEL' and second['last']=='2021-12-30' and second['control_error']<=1.e-12
    assert (second['raw'],second['known'])==(171,145)
    assert last['event']=='COMPLETE' and last['count']==len(rows)==149
    assert sha(b''.join(bits[:-1]))==last['prefix']
    for name,pin in first['files'].items():
        p = HERE/name
        actual = sha(b''.join(p.read_bytes().splitlines(keepends=True)[:24])) if name=='RESULTS.csv' else digest(p)
        assert actual==pin,name
    expected = {(('X1' if n==1 else str(n))+k,l) for n,v in KEYS.items()
                for k in v.split() for l in r.DELAYS if l=='main' or k in ('A','B','C')}
    assert len(rows)==len(expected)
    out = {}
    for item in rows:
        key,h = item['rule'],item['scenario']
        assert item['event']=='DELTA' and (key,h) in expected
        expected.remove((key,h))
        out.setdefault(key,{})[h] = item
    assert not expected
    return out


def render():
    data = read()
    rows = []
    info = []
    for key in PRIMARY+AUX:
        group = data[key]
        main = group['main']
        changes = main['changes']
        mode = 'weight' if 'weight' in changes else 'held'
        before = main['indicators']
        if key in ['108A1','108B1','108C1']:
            assert before['rights']>0
            info.append([key,before['rights'],'*','*','*'])
        elif key in AUX:
            info.append([key,before.get('rights','—'),changes['orders'],changes['fills'],changes[mode]])
        else:
            assert len(group)==4
            rows.append([key,before.get('ranking','—'),before.get('rights','—'),changes['orders'],
                         changes['fills'],changes['held'],*(group[h]['changes'][mode] for h in r.DELAYS)])
    changed = {k for k,g in data.items() if any(any(x['changes'].values()) for x in g.values())}
    assert changed==set(AUX)|set('108A 108B 108C 134A 134B 134C 135A 136C 138A 139A 147C'.split())
    print(table(['Слот','Баллы','Права','Заявки','Сделки','Позиция','Доля','Вход','Выход','Оба'],rows))
    print()
    print(table(['Контроль','Права','Заявки','Сделки','Доля'],info))


if __name__=='__main__':
    render()
