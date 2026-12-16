"""Document checks on registered independent early aggregates, never R22."""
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


report = text('OTCHET_krugi_801_803.md')
previous = text('OTCHET_krugi_798_800.md')
assert report.split('```')[1] == previous.split('```')[1]
assert 'Last Update' in report and 'версия обновлена на следующий день' not in report
ledger = rows('proverka/ledger801.csv')
assert len(ledger) == 1890
expected = [('2016', '1', 'TP_X', '.262188'), ('2016', '5', 'TP_X', '.288568'),
            ('2016', '22', 'TP_X', '.314170'), ('2018', '1', 'TP_X', '.378825'),
            ('2018', '5', 'TP_X', '.416236'), ('2018', '22', 'AP_X', '.425688')]
minima = []
for year, h, rule, value in expected:
    branch = 'full' if year == '2016' else 'T2019'
    cell = {x['rule']: x for x in ledger if
            (x['branch'], x['block'], x['h']) == (branch, year, h)}
    best = min((cell[k] for k in ('AP_X', 'CP_X', 'TP_X')), key=lambda x: D(x['loss']))
    assert best['rule'] == rule and D(f"{D(best['loss']):.6f}") == D(value)
    if h == '22':
        mae = 100 * (D(cell['AP_X']['mae'])/D(cell['XP']['mae'])-1)
        rmse = 100 * (D(cell['AP_X']['rmse'])/D(cell['XP']['rmse'])-1)
        if year == '2018':
            assert f'{mae:.4f}' == '-0.0030' and f'{rmse:.4f}' == '-0.0059'
        else:
            assert mae > 0 and rmse > 0
    minima.append(dict(year=year, h=h, rule=rule, value=best['loss']))
decision801 = rows('proverka/decision801.csv')
assert len(decision801) == 18 and sum(int(x['passed']) for x in decision801) == 0
outer_a = next(x for x in decision801 if
               (x['branch'], x['h'], x['rule']) == ('T2019', '22', 'A'))
assert int(outer_a['wins']) == 2 and int(outer_a['outer']) == 1
effects = rows('proverka/effects801.csv')
for branch, year in [('full', '2016'), ('T2019', '2018')]:
    e = next(x for x in effects if
             (x['branch'], x['block'], x['h'], x['signal']) == (branch, year, '22', 'A'))
    assert (D(e['odd_X']) > 0) == (year == '2018')
summary = rows('proverka/summary802.csv')
groups = rows('proverka/groups802.csv')
assert len(summary) == 54 and len(groups) == 184
ratios = []
for branch, year, rf, rdr in [('full', '2016', '80.8', '41.7'), ('T2019', '2018', '88.4', '35.0')]:
    e = next(x for x in summary if (x['branch'], x['block'], x['h']) == (branch, year, '22'))
    r_f = 100 * D(e['R'])/D(e['F'])
    rd_r = 100 * D(e['RD'])/D(e['R'])
    assert f'{r_f:.1f}' == rf and f'{rd_r:.1f}' == rdr
    ratios.append(dict(year=year, R_F=str(r_f), RD_R=str(rd_r)))
assert all(D(x['R']) > D(x['F'])/2 for x in groups)
decision802 = rows('proverka/decision802.csv')
assert len(decision802) == 30
assert sum(int(x['passed']) for x in decision802 if x['rule'] == 'R') == 6
support = rows('proverka/support803.csv')
personal = rows('proverka/personal803.csv')
gate = rows('proverka/gate803.csv')
assert (len(support), len(personal), len(gate)) == (54, 918, 6)
assert sum(int(x['passed']) for x in gate) == 5
e = next(x for x in support if
         (x['branch'], x['block'], x['h']) == ('full', '2015Q2', '22'))
assert (e['days'], e['n'], e['tail']) == ('37', '619', '8')
assert sum(int(x['k']) > 0 for x in personal if
           (x['branch'], x['block'], x['h']) == ('full', '2015Q2', '22')) == 8
assert 206510 + 1890 == 208400 and 1890 * 3 == 5670 and 54 * 6 == 324
for token in ['24147', '2099', '2038', '6317', '6135', '2102', '2048', '6326', '6198']:
    assert token in report and token in previous
m = rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [int(x['rounds']) for x in m] == [801, 802, 803]
assert [x['result'] for x in m] == ['0 из 18', 'R преобладает в шести из шести', 'поддержка 5 из 6']
text('g006/knowledge/MAP.md')
links = re.findall(r'\]\(([^)]+)\)', report)
assert all((R / x).is_file() for x in links)
widths = [max(map(len, x.splitlines()), default=0) for x in report.split('```')[1::2]]
assert max(widths) <= 60
assert '11 passed in 0.34s' in text('deep_803/RECHECK.txt')
for n in (801, 802, 803):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
for rel in ['kartochki/K804_TECH.md', 'kartochki/K805_krug802.md',
            'g006/sources/S88_CHECK.md', 'g006/sources/S89_LAYOUT_CHECK.md']:
    text(rel)
result = dict(status='PASS_IN_SCOPE', R22='excluded_by_instruction', minima=minima,
              ratios=ratios, links=len(links), widths=widths, early_added=1890,
              values=5670, diagnostic_values=324, cumulative=208400,
              sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(used)})
Path(__file__).with_name('SVODKA_801_803_CHECK.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('PASS: six minima; R/F,RD/R; 184 groups; 803 STOP; counts; links; no R22')
