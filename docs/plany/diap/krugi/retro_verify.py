"""Saved-only integrity, arithmetic and completeness check. No market imports."""
import hashlib
import json
from pathlib import Path
import retro_tables

BASE = Path(__file__).parent
STATE = BASE.parent/'state'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(file):
    return json.loads((STATE/file).read_bytes())


def rows(file):
    return list(map(json.loads,(STATE/file).read_text().splitlines()))


def delta(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max(delta(a[k],b[k]) for k in a)
    return abs(a-b)


def check_pairs():
    log = rows('retro_pairs_author.jsonl')
    pairs = read('retro_pairs.json')
    assert len(pairs)==10
    assert log[-1]['sha256']==digest(STATE/'retro_pairs.json')
    assert log[0]['files']['retro_pairs.py']==digest(BASE/'retro_pairs.py')
    assert log[0]['files']['RETRO_R_PAIRS.md']==digest(BASE.parent/'kartochki/RETRO_R_PAIRS.md')
    diff = delta(pairs,read('retro_pairs_check.json'))
    assert diff<=2e-12
    print('10 pairs',diff)


def check_centres():
    data = read('retro_detail.json')
    book = read('retro_check.json')
    slices = read('retro_check_slices.json')
    proof = read('retro_match.json')
    sha = proof['sha256']
    for name in ['retro_books.py','retro_check.py','retro_compare.py']:
        assert sha[name]==digest(BASE/name)
    for name in ['retro_check.json','retro_check_slices.json']:
        assert sha[name]==digest(STATE/name)
    assert sha['journal.jsonl']==digest(STATE/'retro_author_02.jsonl')
    assert rows('retro_author_02.jsonl')[0]['contract']==digest(BASE.parent/'kartochki/RETRO_R_121.md')
    assert set(data)==set(book)==set(slices)==set(proof['hashes']) and len(data)==120
    for key,v in data.items():
        raw = json.dumps(v,sort_keys=True,allow_nan=False).encode()
        assert hashlib.sha256(raw).hexdigest()==proof['hashes'][key]
        full = {**v['daily'],**v['bars'],**v['trades']}
        assert delta(book[key],{k:full[k] for k in book[key]})<=2e-12
        for field,items in slices[key].items():
            part = v['slices'][field]
            assert all(abs(part.get(k,0)-items.get(k,0))<=2e-12 for k in items.keys()|part.keys())
            assert abs(sum(part.values())-full['net'])<=2e-12
        assert abs(full['net']-(full['body']+full['gap']+full['div']-full['fees']))<=2e-12
        assert abs(full['net']-full['top5']-full['rest'])<=2e-12
        dds = full['drawdowns'].values()
        assert abs(sum(x['dd'] for x in dds)*100/17-v['metrics']['prosadka_pct'])<=2e-12
        assert all(abs(x['dd']-x['sync']-x['other'])<=2e-12 for x in dds)
    assert (BASE/'retro_centres.md').read_text()==retro_tables.render()
    print('120 centres',max(proof['max_delta'].values()))
    return data


def describe(data):
    for strategy in ('S5','S6'):
        values = [v for k,v in data.items() if strategy in k]
        assert len(values)==60
        print(strategy,{k:sum(not v['passed'][k] for v in values) for k in values[0]['passed']})
        print('pass',sum(all(v['passed'].values()) for v in values))
        print('fees reverse sign',sum(-v['daily']['fees']<v['daily']['net']<0 for v in values))
        print('positive rest',sum(v['trades']['rest']>0 for v in values))


if __name__=='__main__':
    check_pairs()
    describe(check_centres())
