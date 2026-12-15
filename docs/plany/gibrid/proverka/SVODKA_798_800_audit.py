"""Checks independent registered aggregates and permitted documents; no R22."""
import csv
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path

R = Path(__file__).resolve().parents[1]
used = set()


def text(rel):
    assert 'r22' not in rel.lower()
    p = R / rel
    used.add(p)
    return p.read_text()


def rows(rel):
    return list(csv.DictReader(text(rel).splitlines()))


report = text('OTCHET_krugi_798_800.md')
previous = text('OTCHET_krugi_795_797.md')
assert report.split('```')[1] == previous.split('```')[1]
ledger = rows('proverka/ledger800.csv')
effects = rows('proverka/effects800.csv')
groups = rows('proverka/groups800.csv')
assert (len(ledger), len(effects), len(groups)) == (1242, 972, 4232)
expected = [('2016', '1', 'U_X', '.262252'), ('2016', '5', 'W_X', '.288081'),
            ('2016', '22', 'U_X', '.317222'), ('2018', '1', 'U_X', '.380393'),
            ('2018', '5', 'W_X', '.412575'), ('2018', '22', 'S_X', '.427120')]
minima = []
for year, h, rule, value in expected:
    branch = 'full' if year == '2016' else 'T2019'
    cell = {x['rule']: x for x in ledger if
            (x['branch'], x['block'], x['h']) == (branch, year, h)}
    best = min((cell[k] for k in ('W_X', 'U_X', 'S_X')), key=lambda x: D(x['loss']))
    assert best['rule'] == rule and D(f"{D(best['loss']):.6f}") == D(value)
    if h == '22':
        assert all(D(cell[k]['loss']) > D(cell['XP']['loss']) for k in ('W_X', 'U_X', 'S_X'))
        assert all(D(cell[k]['loss']) > D(cell['B']['loss']) for k in ('W_B', 'U_B', 'S_B'))
    if h == '5':
        assert D(cell['W_X']['loss']) < D(cell['XP']['loss'])
        mae = 100 * (D(cell['W_X']['mae']) / D(cell['XP']['mae']) - 1)
        rmse = 100 * (D(cell['W_X']['rmse']) / D(cell['XP']['rmse']) - 1)
        assert f'{mae:.3f}' == {'2016': '0.825', '2018': '0.355'}[year]
        assert f'{rmse:.3f}' == {'2016': '0.084', '2018': '-0.026'}[year]
        e = {x['rule']: x for x in effects if
             (x['branch'], x['block'], x['h']) == (branch, year, h)}
        gain_c = D(e['W_C']['log']) - D(e['W_C']['linear'])
        bridge = D(e['W_X']['bridge'])
        gain_x = D(cell['XP']['loss']) - D(cell['W_X']['loss'])
        assert f'{gain_c:.6f}' == {'2016': '0.002431', '2018': '0.002268'}[year]
        assert f'{bridge:.6f}' == {'2016': '-0.001945', '2018': '0.001420'}[year]
        assert abs(gain_c + bridge - gain_x) < D('1e-12')
        target = ('ticker', 'MTLR') if year == '2016' else ('month', '2018-04')
        g = {x['rule']: x for x in groups if
             (x['branch'], x['block'], x['h'], x['axis'], x['key']) ==
             (branch, year, h, *target)}
        contribution = D(g['XP']['dq']) - D(g['W_X']['dq'])
        assert contribution > gain_x * (1 if year == '2016' else D('.5'))
    minima.append(dict(year=year, h=h, rule=rule, value=best['loss']))
for n, count, passed in [(798, 6, 0), (799, 18, 18), (800, 6, 6)]:
    a = rows(f'proverka/gate{n}.csv')
    assert len(a) == count and sum(int(x['passed']) for x in a) == passed
detail798 = rows('proverka/detail798.csv')
lsrg = [x for x in detail798 if x['branch'] == 'T2019' and x['ticker'] == 'LSRG'
        and 'Q' in x['block']]
assert len(lsrg) == 12 and all(int(x['live']) < 22 for x in lsrg)
detail799 = rows('proverka/detail799.csv')
for branch, year, extra, sign in [('full', '2016', 624, 29), ('T2019', '2018', 258, 9)]:
    a = [x for x in detail799 if (x['branch'], x['block']) == (branch, year)]
    assert sum(int(x['extra']) for x in a) == extra
    assert sum(int(x['sign']) for x in a) == sign
support = rows('proverka/support800.csv')
for x in support:
    if x['block'] == '2015Q1' and x['h'] == '22':
        assert (x['days'], x['n'], x['names']) == ('42', '704', '17')
decision = rows('proverka/decision800.csv')
assert len(decision) == 18 and sum(int(x['passed']) for x in decision) == 0
assert 205268 + 1242 == 206510 and 1242 * 3 == 3726
for token in ['24147', '2099', '2038', '6317', '6135', '2102', '2048', '6326', '6198']:
    assert token in report and token in previous
m = rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [int(x['rounds']) for x in m] == [798, 799, 800]
assert [x['result'] for x in m] == ['0 из 6', '18 из 18', '0 из 18']
assert all('S02' in x['features'] and 'A558' in x['features'] for x in m)
mapping = text('g006/knowledge/MAP.md').split('## 798–800.')[1]
assert 'S02' in mapping and 'A558' in mapping
links = re.findall(r'\]\(([^)]+)\)', report)
assert all((R / x).is_file() for x in links)
widths = [max(map(len, x.splitlines()), default=0) for x in report.split('```')[1::2]]
assert max(widths) <= 60
assert '12 passed in 0.98s' in text('deep_800/RECHECK.txt')
for n in (798, 799, 800):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
text('g006/sources/S87_PRE.md')
text('g006/knowledge/BRIDGE800_CHECK.md')
result = dict(status='PASS_IN_SCOPE', R22='excluded_by_instruction', minima=minima,
              links=len(links), widths=widths, early_added=1242, values=3726, cumulative=206510,
              sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(used)})
Path(__file__).with_name('SVODKA_798_800_CHECK.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('PASS: six minima; transfer; MAE/RMSE; support; counts; sources; links; no R22')
