"""Published aggregates only: no forecasts or new outcome openings."""
from pathlib import Path
import csv
import io
import math
import re

import pandas as pd

R = Path(__file__).resolve().parents[1]
G = {'full': {1: .292, 5: .469, 22: .678}, 'T2019': {1: .207, 5: .293, 22: .310}}
G['extended'] = G['full']
BEST = {'full': {1: .3598, 5: .6255, 22: .8010}, 'T2019': {1: .2676, 5: .3711, 22: .3969}}


def read(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def main():
    t = (R/'SVODKA_549_551.md').read_text()
    f = (R/'OTCHET_krugi_549_551.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 549, 550, 551)}
    ru = lambda v, d=6: f'{v:.{d}f}'.replace('.', ',').replace('-', '−')
    for per, h, goal, val, diff, status in re.findall(r'^(full|2019)\s+(1|5|22)\s+([0-9,]+)\s+([0-9,]+)\s+([+−][0-9,]+)\s+(да|выше)\s*$', t, re.M):
        per, h = ('T2019' if per == '2019' else per), int(h)
        v, g = score[152].loc[(per, h, 'H152_P22')], G[per][h]
        assert goal == ru(g, 3) and val == ru(v) and diff.replace('−', '-') == f'{v-g:+.6f}'.replace('.', ',')
        assert status == ('да' if v <= g else 'выше')
    for label, per in [('По 03.02.2026', 'extended'), ('Без 2022', 'full_bez2022')]:
        row = re.search(r'^'+re.escape(label)+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)', t, re.M)
        assert row and list(row.groups()) == [ru(score[152].loc[(per, h, 'H152_P22')]) for h in (1, 5, 22)]
    b0 = pd.read_csv(R/'krug_152/DM_BENCHMARKS.csv')
    b0 = b0[b0.pravilo.eq('H152_P22') & b0.benchmark.eq('harj')].set_index(['period', 'h'])
    rows = re.findall(r'^\s*(1|5|22)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s*$', t, re.M)
    assert len(rows) == 3
    for h, p, h3, h9, without in rows:
        h = int(h)
        q = b0.loc[('full', h)]
        assert [p, h3, h9] == [ru(v, 5) for v in (q.p2, q.p2_holm3_harj, q.p2_holm9)]
        v = b0.loc[('full_bez2022', h), 'p2']
        assert without == (f'{v:.2e}'.replace('.', ',').replace('-', '−') if v < 1e-4 else ru(v, 5))
    print('PASS baseline12M17/6goals/deltas/statuses/15p-Holm')
    candidates = []
    sections = re.findall(r'^### (H(549|550|551)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
    assert len(sections) == 9
    for name, ns, sec in sections:
        n = int(ns)
        candidates.append((n, name))
        s = score[n]
        b = pd.read_csv(R/f'krug_{n}/DM_BENCHMARKS.csv')
        family = b[b.pravilo.eq(name) & b.period.eq('full')].sort_values('p2')
        assert len(family) == 9 and family.benchmark.nunique() == 3
        running = 0.
        for j, row in enumerate(family.itertuples()):
            running = max(running, min(1., (9-j)*row.p2))
            assert math.isclose(running, row.p2_holm9, abs_tol=1e-14, rel_tol=1e-12)
        b = b[b.pravilo.eq(name) & b.benchmark.eq('harj')].set_index(['period', 'h'])
        z = pd.read_csv(R/f'krug_{n}/ZNACH.csv').set_index(['period', 'h', 'pravilo'])
        facts = re.findall(r'^(2017–25|2019|03\.02)\s+(1|5|22)\s+([0-9.]+)\s+([0-9.]+)\s+([+−-][0-9.]+)\s+(да|нет)\s*$', sec, re.M)
        assert len(facts) == 9
        for per, h, goal, val, diff, status in facts:
            per = {'2017–25': 'full', '2019': 'T2019', '03.02': 'extended'}[per]
            h = int(h)
            v, g = s.loc[(per, h, name)], G[per][h]
            assert float(goal) == g and val == f'{v:.6f}'
            assert diff.replace('−', '-') == f'{v-g:+.6f}'
            assert status == ('да' if v <= g else 'нет')
        ps = re.findall(r'^\s*(1|5|22)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s*$', sec, re.M)
        assert len(ps) == 3
        for h, *tokens in ps:
            h = int(h)
            q = b.loc[('full', h)]
            expected = [q.p2, q.p2_holm3_harj, q.p2_holm9, b.loc[('full_bez2022', h), 'p2'], z.loc[('extended', h, name), 'p2']]
            assert tokens == [f'{v:.4g}' for v in expected]
        six = [(p, h) for p in ('full', 'T2019') for h in (1, 5, 22)]
        beats = sum(s.loc[(p, h, name)] < BEST[p][h] for p, h in six)
        hits = sum(s.loc[(p, h, name)] <= G[p][h] for p, h in six)
        levels = [beats == 6, all(s.loc[('full', h, name)] <= v for h, v in ((1, .3), (5, .6), (22, .7))),
                  all(b.loc[('full', h), 'p2'] < .01 for h in (1, 5, 22)), hits == 6]
        assert beats == 5 and hits == 2
        line = re.escape(name)+r'\s+5/6\s+2/6\s+'+r'\s+'.join(r'\+' if v else '−' for v in levels)
        assert re.search(line, f)
    for label, per in [('full', 'full'), ('2019', 'T2019')]:
        q = re.search(r'^'+label+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)\s*\n\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)', t, re.M)
        assert q
        win = [min(candidates, key=lambda x: score[x[0]].loc[(per, h, x[1])]) for h in (1, 5, 22)]
        assert list(q.groups()) == [f'{score[n].loc[(per,h,name)]:.6f}'.replace('.', ',') for h, (n, name) in zip((1, 5, 22), win)]+[name for n, name in win]
    print('PASS 81 goal/fact/delta/status rows,135 p/Holm cells,9 stage rows,6 minima')
    base = score[152].loc[('T2019', 22, 'H152_P22')]
    joint = pd.read_csv(R/'deep_551/JOINT.csv')
    for k, expected in ((5, .364963), (22, .358710), (63, .359703)):
        row = joint[joint.period.eq('T2019') & joint.h.eq(22) & joint.k.eq(k)].iloc[0]
        assert f'{base-row.oracle:.6f}' == f'{expected:.6f}'
        if k == 22:
            assert f'{min(row.c12, row.c13, row.c23):.3f}' == '0.657'
            assert f'{max(row.c12, row.c13, row.c23):.3f}' == '0.833'
    print('PASS JOINT four-way minima and P22 correlations')
    for per, expected, sign in [('full', .010930, -1), ('full_bez2022', .000178, 1), ('T2019', .014235, 1)]:
        delta = score[551].loc[(per, 22, 'H551_P63')]-score[152].loc[(per, 22, 'H152_P22')]
        assert math.copysign(1, delta) == sign and f'{abs(delta):.6f}' == f'{expected:.6f}'
    q = pd.read_csv(R/'deep_551/SUMMARY.csv').query("rule=='H551_P63' and period=='full' and h==22").iloc[0]
    assert q.rmse > q.rmse0 and q.mae > q.mae0 and f'{q.dm0:.3f}' == '1.290' and f'{q.dm:.3f}' == '1.227'
    timing = pd.read_csv(R/'early_551/timing.csv')
    assert len(timing) == 18
    assert timing.loc[timing.h.eq(5), 'advantage'].gt(0).all()
    assert timing.loc[timing.h.eq(22) & timing.branch.eq('T2019'), 'advantage'].lt(0).all()
    transfer = pd.read_csv(R/'early_550/transfer.csv')
    assert len(transfer) == 288 and set(transfer['shift']) == set(range(1, 17))
    decomp = pd.read_csv(R/'early_549/decomposition.csv').set_index(['branch', 'h', 'rule'])
    for branch in ('full', 'T2019'):
        assert decomp.loc[(branch, 22, 'P63'), 'market'] < decomp.loc[(branch, 22, 'I'), 'market']
        assert decomp.loc[(branch, 22, 'P63'), 'personal'] > decomp.loc[(branch, 22, 'I'), 'personal']
    diagnostic = pd.read_csv(R/'early_550/diagnostics.csv')
    for branch, count in [('full', 2), ('T2019', 4)]:
        q = diagnostic[diagnostic.branch.eq(branch) & diagnostic.h.eq(22) & diagnostic.k.eq(22)]
        assert q.j.ne(q.common).sum() == count
    val = pd.read_csv(R/'early_551/validation.csv')
    annual = val[val.block.isin(['2016', '2018'])]
    assert len(annual) == 18
    # K554 §13: diagonal=Vc; timing comparison is separate.
    assert annual.model.gt(annual.diagonal).all()
    print('PASS H551 deltas,RMSE/MAE,DM,timing18 and permutation288')
    attempts = [x for x in read(R/'POPYTKI.csv') if int(x['krug']) <= 551]
    opens = [x for x in read(R/'OTKRYTIYA.csv') if int(x['krug']) <= 551]
    assert len(attempts) == 22743 and [int(x['nomer']) for x in attempts] == list(range(1, 22744))
    assert {p: (len({x['pravilo'] for x in opens if x['period'] == p}), sum(x['period'] == p for x in opens)) for p in ('full', 'T2019')} == {'full': (1982, 5966), 'T2019': (1921, 5784)}
    assert 84+len(transfer)+len(timing) == 390
    assert 22743+160+3+390 == 23296 and 1921+3+3 == 1927 and 5784+3+24 == 5811
    assert f'{.05*(1.2-1-math.log(1.2))-.04*(1/1.2-1+math.log(1.2)):.6f}' == '0.000258'
    width = max(len(line) for block in re.findall(r'```\n(.*?)```', f, re.S) for line in block.splitlines())
    assert width <= 60
    print('PASS ledgers22743/1982/1921/5966/5784;combined23296/1982/1927/5966/5811;scenario,width', width)


if __name__ == '__main__':
    main()
