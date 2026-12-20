"""Reconcile every changed comparator with the relevant old and new primary."""
from ybase import ACTIVE,CANDIDATES,S2,S3,HERE,archive,digest,json
from yinspect import table,a,read_book
from ycheck import MAP,stamp
from y2cuts import read as saved
from payreport173 import AUX
import history149


def net(z):
    return (z['main_G']-z['main_C'])[-1765:]*a.PP


def origin(label):
    n = 76 if label.startswith('76') else int(label[:3])
    return archive(n,label[len(str(n)):])


def validate():
    dates = a.read_dates()
    masks = a.rubrics(dates)
    mapping = {}
    for n in range(5):
        _,_,_,_,_,_,_,files = read_book(n,'01')
        for name,body in files.items():
            assert body==(HERE/name).read_text()
        for key,old in zip(CANDIDATES[n],ACTIVE[n].split()):
            assert MAP[n][key]==old and old not in mapping
            mapping[old] = (n,key)
    assert len(mapping)==11
    changed = {'76A2':'76A','76B2':'76B','76C2':'76C','108A1':'108A','108B1':'108B',
               '108C1':'108C','134G':'134A','134J':'134B','134F':'134C','135G':'135A',
               '138H':'138A','139H':'139A','139F':'139A'}
    assert set(changed)==set(AUX)
    rows = []
    for ref,main in changed.items():
        i,key = mapping.get(main,(0,None))
        new = next(k for k,v in MAP[i].items() if v==ref) if i else ref[2:]
        with origin(main) as base,origin(ref) as other,saved(i,new) as adjusted:
            old = net(base)-net(other)
            if i:
                with saved(i,key) as now:
                    fresh = net(now)-net(adjusted)
            else:
                fresh = net(base)-net(adjusted)
            values = [round(v[masks[h]].sum(),5) for v in (old,fresh) for h in ('h1','h2')]
            rows.append([main,ref,('Y'+str(i)+key if i else main),'Y'+str(i)+new,*values])
    print(table(['Основная','Пара','Теперь','Пара Y','До, I','До, II','Теперь, I','Теперь, II'],rows))
    original = {}
    x = {}
    y = {}
    for number in range(70,150):
        folder = S3 if number<110 else S2
        data = json.loads((folder/f'out{number}.json').read_text())
        for key,rec in data['candidates'].items():
            original[str(number)+key] = rec
    for target,source in history149.fix.items():
        data = json.loads((S2/'corrections'/f'out{target[1]}.json').read_text())
        x[source] = data['candidates'][target[-1]]
    for old,(n,k) in mapping.items():
        data = json.loads((HERE/f'out{n}.json').read_text())
        y[old] = data['candidates'][k]
    assert set(x).isdisjoint(y) and len(original)==240
    rows = []
    for name,pool in [('Исходные',original),('После X',dict(original,**x)),('После X и Y',dict(original,**x,**y))]:
        for first in (70,110):
            subset = [r for key,r in pool.items() if first<=int(key[:-1])<first+40]
            full = [v for v in subset if stamp(v)]
            strengths = [sum(v['metrics']['main']['full'][k]>=target for v in subset)
                         for k,target in (('sharpe',.620),('ret',16.4),('dd',-34.9),('wr',51.6))]
            both = sum(all(v['controls']['K0']['trading_delta_pp']['main'][h]>0 for h in ('h1','h2'))
                       for v in subset)
            rows.append([name,first,len(subset),*strengths,len(full),both,
                         sum(bool(v['insufficient']) for v in subset),sum(v['passes_numeric'] for v in subset)])
    print()
    print(table(['Срез','С','Книг','Шарп','Год','Просадка','Приб. дни','Все','К0 обе',
                 'Недостаточно','Численный допуск'],rows))
    print()
    print('Сводные номера и SHA-256 по соответствующим out в payments')
    for n in range(5):
        row = json.loads((HERE/f'out{n}.json').read_text())
        print(f'* Y{n}, {len(row["candidates"])} основных, `{digest(HERE/f"out{n}.json")}`')


if __name__=='__main__':
    validate()
