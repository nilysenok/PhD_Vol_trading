"""Permitted documents and independent registered early aggregates only."""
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


report = text('OTCHET_krugi_795_797.md')
previous = text('OTCHET_krugi_792_794.md')
assert report.split('```')[1] == previous.split('```')[1]
assert 'Во всех блоках соблюдён прежний численный допуск' in report
expected = {
    796: [('C_J', '.263040'), ('C_J', '.290805'), ('A_J', '.315555'),
          ('A_J', '.377044'), ('C_J', '.417682'), ('C_J', '.425955')],
    797: [('I_J', '.263059'), ('I_J', '.290854'), ('I_J', '.315614'),
          ('I_J', '.377218'), ('I_J', '.417989'), ('I_J', '.426248')],
}
minima = []
panels = {}
for n in (796, 797):
    ledger = rows(f'proverka/ledger{n}.csv')
    assert len(ledger) == {796: 1566, 797: 1998}[n]
    names = ('A_J', 'C_J', 'T_J') if n == 796 else ('I_J', 'M_J', 'V_J')
    j = 0
    for branch, year in [('full', '2016'), ('T2019', '2018')]:
        for h in ('1', '5', '22'):
            cell = {x['rule']: x for x in ledger if
                    (x['branch'], x['block'], x['h']) == (branch, year, h)}
            panels[n, year, h] = cell
            best = min((cell[k] for k in names), key=lambda x: D(x['loss']))
            rule, value = expected[n][j]
            assert best['rule'] == rule
            assert D(f"{D(best['loss']):.6f}") == D(value)
            if year == '2018' and h == '1':
                assert all(D(cell[k]['loss']) < D(cell['XP']['loss']) for k in names)
            if n == 797:
                for suffix in ('J', 'Dg'):
                    sequence = [D(cell[f'{k}_{suffix}']['loss']) for k in ('Z', 'I', 'M', 'V')]
                    assert all(a < b for a, b in zip(sequence, sequence[1:]))
            minima.append(dict(round=n, year=year, h=h, rule=rule, value=best['loss']))
            j += 1
    decision = rows(f'proverka/decision{n}.csv')
    assert len(decision) == 18 and sum(int(x['passed']) for x in decision) == 0
c = panels[796, '2018', '22']
gain = D(c['O_Dg']['loss']) - D(c['C_J']['loss'])
assert abs(gain - D('.00048675')) < D('.000000005')
contrasts = rows('proverka/contrasts796.csv')
for branch, year in [('full', '2016'), ('T2019', '2018')]:
    row = next(x for x in contrasts if
               (x['branch'], x['block'], x['h'], x['rule']) == (branch, year, '22', 'C_J'))
    assert (D(row['interaction']) > 0) == (year == '2018')
    if year == '2018':
        assert abs(D(row['interaction'])-D('.000317')) < D('.0000005')
        assert abs(sum(D(row[k]) for k in ('input', 'joint', 'interaction'))-gain) < D('1e-12')
assert D(c['C_J']['loss']) > D(c['XP']['loss'])
assert abs(D(c['C_J']['loss']) - D(c['XP']['loss']) - D('.000032')) < D('.0000005')
c1 = panels[796, '2018', '1']
assert f"{D(c1['O_J']['loss']):.6f}" == '0.373653'
c2 = panels[797, '2018', '22']
mae = 100 * (D(c2['V_J']['mae'])/D(c2['XP']['mae'])-1)
rmse = 100 * (D(c2['V_J']['rmse'])/D(c2['XP']['rmse'])-1)
assert f'{mae:.3f}' == '-0.136' and f'{rmse:.3f}' == '0.021'
detail = rows('proverka/detail795.csv')
assert len(detail) == 306
outer = [x for x in detail if (x['branch'], x['block']) == ('T2019', '2018')]
assert sum(int(x['both']) for x in outer) == 4318
assert sum(int(x['opposite']) for x in outer) == 1630
gate = rows('proverka/gate795.csv')
assert len(gate) == 6 and sum(int(x['passed']) for x in gate) == 6
assert 1566 + 1998 == 3564 and 3564 * 3 == 10692
assert 201704 + 3564 == 205268
for token in ['24147', '2099', '2038', '6317', '6135', '2102', '2048', '6326', '6198']:
    assert token in report and token in previous
m = rows('g006/knowledge/MECHANISMS.csv')[-3:]
assert [int(x['rounds']) for x in m] == [795, 796, 797]
assert [x['result'] for x in m] == ['6 из 6 по входам', '0 из 18', '0 из 18']
text('g006/knowledge/MAP.md')
links = re.findall(r'\]\(([^)]+)\)', report)
assert all((R / x).is_file() for x in links)
widths = [max(map(len, x.splitlines()), default=0) for x in report.split('```')[1::2]]
assert max(widths) <= 60
assert '13 passed in 0.72s' in text('deep_797/RECHECK.txt')
for n in (795, 796, 797):
    assert 'PASS' in text(f'proverka/VERDIKT_{n}.md')
    text(f'deep_{n}/ANALIZ.md')
text('g006/sources/S86_CHECK.md')
text('g006/knowledge/JOINT796_CHECK.md')
result = dict(status='PASS_IN_SCOPE', R22='excluded_by_instruction', minima=minima,
              mae_percent=str(mae), rmse_percent=str(rmse), links=len(links), widths=widths,
              early_added=3564, values=10692, cumulative=205268,
              sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(used)})
Path(__file__).with_name('SVODKA_795_797_CHECK.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('PASS: 12 minima, signs, interactions, MAE/RMSE, ledger counts, verdicts, links; no R22')
