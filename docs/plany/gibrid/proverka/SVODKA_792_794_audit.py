"""Registered independent aggregates and permitted documents, never R22."""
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


report = text('OTCHET_krugi_792_794.md')
previous = text('OTCHET_krugi_789_791.md')
assert report.split('```')[1] == previous.split('```')[1]
ledger = rows('proverka/ledger794.csv')
assert len(ledger) == 702
expected = [('2016', '1', '.262190', '.262147', '.262156'),
            ('2016', '5', '.288567', '.288552', '.288555'),
            ('2016', '22', '.314174', '.314168', '.314170'),
            ('2018', '1', '.378837', '.378403', '.378423'),
            ('2018', '5', '.416263', '.416109', '.416137'),
            ('2018', '22', '.425923', '.425857', '.425870')]
minima = []
for year, h, xp, own, minimum in expected:
    branch = 'full' if year == '2016' else 'T2019'
    cell = {x['rule']: x for x in ledger if
            (x['branch'], x['block'], x['h']) == (branch, year, h)}
    best = min((cell[k] for k in ('L', 'F', 'R')), key=lambda x: D(x['loss']))
    assert best['rule'] == 'R'
    for k, number in [('XP', xp), ('U', own), ('R', minimum)]:
        assert D(f"{D(cell[k]['loss']):.6f}") == D(number)
    assert all(D(cell['U']['loss']) < D(cell[k]['loss']) < D(cell['XP']['loss'])
               for k in ('L', 'F', 'R'))
    if (year, h) == ('2018', '1'):
        assert D(cell['L']['loss']) < D(cell['N']['loss'])
    if h == '22':
        assert D(cell['L']['loss']) > D(cell['N']['loss'])
    minima.append(dict(year=year, h=h, rule=best['rule'], value=best['loss']))
gate792 = rows('proverka/gate792.csv')
assert len(gate792) == 18
assert {k: sum(int(x['passed']) for x in gate792 if x['channel'] == k)
        for k in 'SIP'} == {'S': 3, 'I': 0, 'P': 0}
gate793 = rows('proverka/gate793.csv')
assert len(gate793) == 24 and sum(int(x['passed']) for x in gate793) == 0
summary793 = rows('proverka/summary793.csv')
for branch, year, count in [('full', '2016', 0), ('T2019', '2018', 9)]:
    row = next(x for x in summary793 if
               (x['branch'], x['block'], x['h'], x['channel']) == (branch, year, '22', 'L'))
    assert int(row['transfer']) == count
decisions = rows('proverka/decision794.csv')
assert len(decisions) == 18 and sum(int(x['passed']) for x in decisions) == 0
assert 201002 + 702 == 201704 and 702 * 3 == 2106
for token in ['24147', '2099', '2038', '6317', '6135', '2102', '2048', '6326', '6198']:
    assert token in report and token in previous
m = rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [int(x['rounds']) for x in m] == [792, 793, 794]
assert [x['result'] for x in m] == ['S 3 из 6', '0 из 24', '0 из 18']
mapping = text('g006/knowledge/MAP.md').split('## 792–794.')[1]
assert 'личного U' in mapping and 'новое наблюдение' in mapping
links = re.findall(r'\]\(([^)]+)\)', report)
assert all((R / x).is_file() for x in links)
widths = [max(map(len, x.splitlines()), default=0) for x in report.split('```')[1::2]]
assert max(widths) <= 60
assert '14 passed in 1.02s' in text('deep_794/TESTS.txt')
for n in (792, 793, 794):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
for rel in ['kartochki/K797_NAME.md', 'g006/sources/S85_CHECK.md',
            'g006/knowledge/LITERATURE800_CHECK.md']:
    text(rel)
result = dict(status='PASS_IN_SCOPE', R22='excluded_by_instruction', minima=minima,
              links=len(links), widths=widths, early_added=702, values=2106,
              cumulative=201704,
              sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(used)})
Path(__file__).with_name('SVODKA_792_794_CHECK.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('PASS: six L/F/R minima, own U, S/I/P, 24/18 decisions, counts, links; R22 excluded')
