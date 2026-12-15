"""Document/registered aggregate checks; no forecast panels or author code."""
import csv
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent
used = set()


def read(rel):
    p = ROOT / rel
    used.add(p)
    return p.read_text()


def rows(rel):
    return list(csv.DictReader(read(rel).splitlines()))


report = read('OTCHET_krugi_783_785.md')
expected = {
    783: [('W_F', '0.259134'), ('W_F', '0.285773'),
          ('U_F', '0.304821'), ('U_F', '0.388666'),
          ('W_F', '0.429173'), ('W_F', '0.441134')],
    784: [('W_Z', '0.258069'), ('W_Z', '0.283596'),
          ('W_Z', '0.302955'), ('U_Z', '0.385899'),
          ('U_Z', '0.424337'), ('W_Z', '0.430548')],
}
minima = []
level_checks = []
for n in (783, 784):
    ledger = rows(f'proverka/ledger{n}.csv')
    assert len(ledger) == {783: 1188, 784: 1890}[n]
    candidates = {q + '_' + s for q in 'UVW'
                  for s in ('F' if n == 783 else 'RSZ')}
    j = 0
    for branch, year in [('full', '2016'), ('T2019', '2018')]:
        for h in ('1', '5', '22'):
            cell = [r for r in ledger if
                    (r['branch'], r['block'], r['h']) == (branch, year, h)]
            selected = [r for r in cell if r['rule'] in candidates]
            assert len(selected) == len(candidates)
            best = min(selected, key=lambda r: D(r['loss']))
            name, number = expected[n][j]
            assert (best['rule'], f"{D(best['loss']):.6f}") == (name, number)
            minima.append(dict(round=n, year=year, h=h, rule=name,
                               value=best['loss'], candidates=len(selected)))
            j += 1
            if n == 784:
                base = {r['rule']: r for r in cell}
                assert D(base['L0']['loss']) < D(base['F0']['loss'])
                assert (D(base['L0']['loss']) < D(base['XP']['loss'])) == (year == '2016')
                if h == '22':
                    assert D(base['L0']['mae']) > D(base['F0']['mae'])
                    assert (D(base['L0']['rmse']) > D(base['F0']['rmse'])) == (year == '2016')
                level_checks.append([year, h, 'pass'])
    decisions = rows(f'proverka/decision{n}.csv')
    assert len(decisions) == {783: 18, 784: 54}[n]
    assert sum(int(r['passed']) for r in decisions) == 0
summary = rows('proverka/summary785.csv')
assert len(summary) == 24
for branch, count, flips, boundary in [('full', 4267, 11, 68), ('T2019', 4301, 19, 204)]:
    outer = next(r for r in summary if
                 (r['branch'], r['h'], r['kind'], r['scope']) == (branch, '22', 'I', 'outer'))
    assert (int(outer['n']), int(outer['flip'])) == (count, flips)
    assert D(outer['R']) / D(outer['Nold']) < D('.01')
    h1 = next(r for r in summary if
              (r['branch'], r['h'], r['kind'], r['scope']) == (branch, '1', 'I', 'outer'))
    assert D('.08') < D(h1['flip']) / D(h1['n']) < D('.083')
    total = next(r for r in summary if
                 (r['branch'], r['h'], r['kind'], r['scope']) == (branch, '22', 'G', 'total'))
    assert int(total['interact']) == int(total['n']) == boundary
    assert boundary // 17 == {'full': 4, 'T2019': 12}[branch]
gate = rows('proverka/gate785.csv')
assert len(gate) == 12
assert sum(int(r['passed']) for r in gate if r['kind'] == 'I') == 6
assert sum(int(r['passed']) for r in gate if r['kind'] == 'G') == 0
assert 1188 + 1890 == 3078 and 3078 * 3 == 9234
assert 195440 + 3078 == 198518
old = read('SVODKA_588_590.md')
table = report.split('```')[1].split(' p full')[0].strip()
normal = lambda x: ' '.join(x.split()).rstrip('.')
old_normal = normal(old)
for line in table.splitlines():
    if line.strip():
        assert normal(line) in old_normal
previous = read('OTCHET_krugi_780_782.md')
for line in report.split(' p full')[1].split('```')[0].splitlines()[1:]:
    if line.strip():
        assert normal(line) in normal(previous)
for token in ['24147', '2099', '2038', '6317', '6135', '2102', '2048', '6326', '6198']:
    assert token in previous and token in report
mechanisms = rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [int(r['rounds']) for r in mechanisms] == [783, 784, 785]
assert [r['result'] for r in mechanisms] == ['0 из 18', '0 из 54', '6 из 6 внутри блоков']
mapping = read('g006/knowledge/MAP.md').split('## 783–785.')[1]
assert 'меньше 1%' in mapping and 'не хватает разных дат' in mapping
links = re.findall(r'\]\(([^)]+)\)', report)
assert all((ROOT / x).is_file() for x in links)
widths = [max(map(len, block.splitlines()), default=0)
          for block in report.split('```')[1::2]]
assert max(widths) <= 60
assert '14 passed' in read('deep_785/TESTS.txt')
for n in (783, 784, 785):
    assert 'PASS' in read(f'proverka/VERDIKT_{n}.md')
result = dict(status='PASS', minima=minima, level_checks=level_checks,
              links=len(links), table_widths=widths, early_added=3078,
              numbers_added=9234, cumulative=198518,
              sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(used)})
(OUT / 'SVODKA_783_785_CHECK.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('PASS: 12 minima; 3/9 candidates; 6 level contrasts; gates; counters; links; widths')
