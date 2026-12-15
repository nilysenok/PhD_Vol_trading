"""Checks registered independent early aggregates and documents only."""
import csv
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path

R = Path(__file__).resolve().parents[1]
used = set()


def text(rel):
    p = R / rel
    used.add(p)
    return p.read_text()


def rows(rel):
    return list(csv.DictReader(text(rel).splitlines()))


report = text('OTCHET_krugi_786_788.md')
previous = text('OTCHET_krugi_783_785.md')
assert report.split('```')[1] == previous.split('```')[1]
ledger = rows('proverka/ledger788.csv')
effects = rows('proverka/effects788.csv')
assert len(ledger) == 1620 and len(effects) == 1350
candidates = {f'{a}_{b}' for a in 'FPS' for b in 'ODM'}
expected = [('F_O', '.257151', '.262190', '.256842'),
            ('F_D', '.288226', '.288567', '.288609'),
            ('P_O', '.305207', '.314174', '.304601'),
            ('P_D', '.388316', '.378837', '.389980'),
            ('S_O', '.438417', '.416263', '.439907'),
            ('S_M', '.441645', '.425923', '.443723')]
minima = []
j = 0
for branch, year in [('full', '2016'), ('T2019', '2018')]:
    for h in ('1', '5', '22'):
        cell = [x for x in ledger if
                (x['branch'], x['block'], x['h']) == (branch, year, h)]
        base = {x['rule']: x for x in cell}
        can = [x for x in cell if x['rule'] in candidates]
        assert len(can) == 9
        best = min(can, key=lambda x: D(x['loss']))
        rule, value, xp, k = expected[j]
        assert best['rule'] == rule
        assert D(f"{D(best['loss']):.6f}") == D(value)
        assert D(f"{D(base['XP']['loss']):.6f}") == D(xp)
        assert D(f"{D(base['K']['loss']):.6f}") == D(k)
        assert D(base['K']['mae']) < D(base['XP']['mae'])
        assert (D(base['K']['rmse']) > D(base['XP']['rmse'])) == (year == '2018' and h != '1')
        if year == '2018':
            assert all(D(base['XP']['loss']) < D(x['loss']) for x in can)
        minima.append(dict(year=year, h=h, rule=rule, value=best['loss']))
        if h == '22':
            for rule0 in [f'{a}_{b}' for a in 'FPS' for b in 'OD']:
                assert D(base[rule0]['loss']) > D(base['K']['loss'])
            e = {x['rule']: x for x in effects if
                 (x['branch'], x['block'], x['h']) == (branch, year, h)}
            target = D('-.002657') if year == '2016' else D('.002078')
            assert D(f"{D(e['S_M']['gain']):.6f}") == target
            if year == '2018':
                assert D(f"{D(base['K']['loss'])-D(base['XP']['loss']):.6f}") == D('.017800')
                assert D(f"{D(e['K']['bottom']):.6f}") == D('-.013735')
                assert D(e['K']['gain']) - D(e['K']['bottom']) < 0
        j += 1
decisions = rows('proverka/decision788.csv')
assert len(decisions) == 54 and sum(int(x['passed']) for x in decisions) == 0
annual = {}
for n in (786, 787):
    a = rows(f'proverka/annual{n}.csv')
    assert len(a) == 136
    a = [x for x in a if x['branch'] == 'T2019' and x['year'] in ('2015', '2016', '2017', '2018')]
    assert len(a) == 68 and sum(int(x['days']) for x in a) == 17126
    annual[n] = sum(int(x['ready']) for x in a)
    g = rows(f'proverka/gate{n}.csv')
    assert len(g) == 18
    assert sum(int(x['fpassed']) for x in g) == {786: 9, 787: 18}[n]
    if n == 786:
        assert sum(int(x['single'])-int(x['ready']) for x in a) == 727
        losses = {name: sum(int(x['single'])-int(x['ready']) for x in a if x['ticker'] == name)
                  for name in ('LSRG', 'PHOR', 'OGKB')}
        assert losses == dict(LSRG=291, PHOR=221, OGKB=160)
        assert sum(losses.values()) == 672
assert annual == {786: 15889, 787: 17099}
assert 198518 + 1620 == 200138 and 1620 * 3 == 4860
for token in ['24147', '2099', '2038', '6317', '6135', '2102', '2048', '6326', '6198']:
    assert token in report and token in previous
m = rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [int(x['rounds']) for x in m] == [786, 787, 788]
assert [x['result'] for x in m] == ['9 из 18', '18 из 18', '0 из 54']
mapping = text('g006/knowledge/MAP.md').split('## 786–788.')[1]
assert '46 контрольными' in mapping and 'не дала допуска' in mapping
links = re.findall(r'\]\(([^)]+)\)', report)
assert all((R / x).is_file() for x in links)
widths = [max(map(len, x.splitlines()), default=0) for x in report.split('```')[1::2]]
assert max(widths) <= 60
assert '10 passed' in text('deep_788/TESTS.txt')
for n in (786, 787, 788):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
result = dict(status='PASS', minima=minima, coverage=annual, links=len(links),
              table_widths=widths, early_added=1620, values=4860, cumulative=200138,
              sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(used)})
Path(__file__).with_name('SVODKA_786_788_CHECK.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('PASS: six nine-candidate minima; XP/K; effects; both coverage groups; counts; links')
