"""Audit of published aggregates only; never reads forecast/source panels."""
from pathlib import Path
import argparse
import hashlib
import pandas as pd
import re
import math

G = {'full': {1: .292, 5: .469, 22: .678}, 'T2019': {1: .207, 5: .293, 22: .310}}
G['extended'] = G['full']
BEST = {'full': {1: .3598, 5: .6255, 22: .8010}, 'T2019': {1: .2676, 5: .3711, 22: .3969}}


R = Path(__file__).resolve().parents[1]

def check_early():
    p = R/'g006/knowledge/EARLY_567_569.csv'
    e = pd.read_csv(p, float_precision='round_trip')
    keys = ['round', 'branch', 'block', 'h', 'k', 'field', 'source']
    assert len(e) == 810 and not e.duplicated(keys).any()
    assert e.attempts.eq(1).all() and e.openings.eq(0).all()
    assert e.groupby(['round', 'field']).size().to_dict() == {
        (567, 'loss'):162, (568, 'loss'):162, (568, 'brier'):162,
        (568, 'brier_t'):162, (569, 'loss'):162}
    expected = {f'early_{n}/unbounded.csv' for n in (567,568,569)} | {'early_568/calibration.csv'}
    assert set(e.source) == expected
    for source, g in e.groupby('source'):
        q = R/source
        assert g.sha256.nunique() == 1
        assert hashlib.sha256(q.read_bytes()).hexdigest() == g.sha256.iloc[0]
        v = pd.read_csv(q, float_precision='round_trip').set_index(['branch','block','h','k'])
        assert len(v) == 162 and v.index.is_unique
        assert set(v.index.get_level_values('h')) == {1,5,22}
        assert set(v.index.get_level_values('k')) == {5,22,63}
        assert set(v.index.get_level_values('branch')) == {'full','T2019'}
        for row in g.itertuples():
            value = v.loc[(row.branch,row.block,row.h,row.k),row.field]
            assert value == row.value, (source,row.Index,value,row.value)
    assert e.loc[e.field.str.startswith('brier'),'value'].between(0,1).all()
    labels = ['552_554','555_557','558_560','561_563','564_566','567_569']
    total = 390 + sum(pd.read_csv(R/f'g006/knowledge/EARLY_{label}.csv',usecols=['attempts']).attempts.sum() for label in labels)
    assert total == 3906
    print('PASS EARLY: 810 exact values = 486 loss + 162 Brier + 162 Brier control; 4 source SHAs; no outcome openings.')
    print('PASS cumulative additional early attempts: 3906 (390 preceding entries anchored in preceding audit).')
    return int(total)

def check_ledgers(early):
    a = pd.read_csv(R/'POPYTKI.csv'); a = a[a.krug.le(569)]
    o = pd.read_csv(R/'OTKRYTIYA.csv'); o = o[o.krug.le(569)]
    assert a.krug.max() == 569, 'Final main ledger through 569 not yet published'
    assert len(a) == 23391 and a.nomer.tolist() == list(range(1,23392))
    counts = {p:(o[o.period.eq(p)].pravilo.nunique(),int(o.period.eq(p).sum())) for p in ['full','T2019']}
    assert counts == {'full':(2036,6128),'T2019':(1975,5946)}, counts
    tail = o.iloc[-1]
    assert tuple(tail[['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019']]) == (2036,1975,6128,5946)
    reserve = R/'g006/reserve'
    r1 = pd.read_csv(reserve/'r1/registry.csv'); r2 = pd.read_csv(reserve/'r2/registry.csv')
    old = len(r1)+len(r2)+sum(pd.read_csv(reserve/f'r{j}/registry.csv').kind.eq('new').sum() for j in [3,4,5,6])+pd.read_csv(reserve/'r7/out/registry.csv').attempt.sum()
    r9 = pd.read_csv(reserve/'r9/out/registry.csv')
    assert old == 160 and r9.attempts.sum() == r9.pairs.sum() == 3 and r9.diagnostic_numbers.sum() == 24
    assert len(r1) == 3 and r1.period.eq('T2019').all()
    assert r9.full.eq(0).all() and r9.forecast.eq(0).all()
    canonical = reserve/'r10a/out/3387e0e50dfc_20261215T011658895738Z_R1_20261215T012101250778Z/R10A_EARLY_LEDGER.csv'
    r10a = pd.read_csv(canonical,usecols=['kind','attempts','full_openings','test2019_openings'])
    assert len(r10a) == 1200 and r10a.attempts.sum() == 432
    assert r10a.full_openings.sum() == r10a.test2019_openings.sum() == 0
    r10b = pd.read_csv(reserve/'r10b/out/register.csv')
    r11 = pd.read_csv(reserve/'r11/out/register.csv')
    assert len(r10b) == 1 and r10b.attempts.sum() == r10b.pairs.sum() == 1 and r10b.numbers.sum() == 12
    assert len(r11) == 3 and r11.id.tolist() == ['R11D','R11M','R11H']
    assert r11.attempts.eq(1).all() and r11.pairs.eq(1).all() and r11.numbers.tolist() == [10,10,4]
    assert r11.period.eq('T2019').all() and r11.h.eq(22).all()
    assert len(a)+early+old+r9.attempts.sum()+r10a.attempts.sum()+r10b.attempts.sum()+r11.attempts.sum() == 27896
    assert counts['T2019'][0]+3+3+1+3 == 1985
    assert counts['T2019'][1]+3+24+12+24 == 6009
    print('PASS main23391; pairs2036/1975,numbers6128/5946; reserve163+432+1+3; all27896,pairs2036/1985,numbers6128/6009.')

def check_texts():
    t = (R/'SVODKA_567_569.md').read_text()
    f = (R/'OTCHET_krugi_567_569.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 567, 568, 569)}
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
    print('PASS baseline12M17/6goals/deltas/statuses/12p-Holm')
    candidates = []
    level_rows = []
    sections = re.findall(r'^### (H(567|568|569)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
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
        level_rows.append(levels)
        line = re.escape(name)+rf'\s+{beats}/6\s+{hits}/6\s+'+r'\s+'.join(r'\+' if v else '−' for v in levels)
        assert re.search(line, f)
    for label, per in [('full', 'full'), ('2019', 'T2019')]:
        q = re.search(r'^'+label+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)\s*\n\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)', t, re.M)
        assert q
        win = [min(candidates, key=lambda x: score[x[0]].loc[(per, h, x[1])]) for h in (1, 5, 22)]
        assert list(q.groups()) == [f'{score[n].loc[(per,h,name)]:.6f}'.replace('.', ',') for h, (n, name) in zip((1, 5, 22), win)]+[name for n, name in win]
    assert [sum(row[j] for row in level_rows) for j in range(4)]==[3,5,0,0]
    print('PASS 81 goal/fact/delta/status rows,135 p/Holm cells,9 stage rows,6 minima;stage counts3/5/0/0')
    width=max(len(line) for block in re.findall(r'```\n(.*?)```',f,re.S) for line in block.splitlines());assert width<=60
    print('PASS published baseline,81 candidate rows,135 p/Holm cells,9 stages,6 minima; width',width)
    check_narrative(t, f, score)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--early-only',action='store_true'); args=parser.parse_args()
    early=check_early()
    if not args.early_only:
        check_ledgers(early)
        check_texts()

def check_narrative(t, f, score):
    joined=' '.join(t.split())
    assert 'Основной реестр 23391 попытка, 2036/1975 пар, 6128/5946 чисел' in joined
    assert '27896 попыток, 2036/1985 пар, 6128/6009 чисел' in joined
    assert '3906 ранними контролями' in joined and '486 контролей V и 324 ранние проверки Brier' in joined
    footer=' '.join(f.split())
    assert 'К концу круга 569 учтено 23391 попыток' in footer
    assert '2036 и 1975 пар, 6128 и 5946 чисел' in footer
    def token(v,d=6):
        x=f'{v:.{d}f}'.replace('.',',').replace('-','−')
        assert x in t.replace('-','−'), x
    v={n:pd.read_csv(R/f'proverka/early_{n}/validation.csv').set_index(['branch','block','h','k']) for n in (567,568,569)}
    for n in (567,569):
        a=pd.read_csv(R/f'proverka/ADMISSION_{n}.csv')
        assert len(a)==9 and not a.passed.any()
    a=pd.read_csv(R/'proverka/ADMISSION_568.csv')
    assert len(a)==18 and not a['pass'].any() and len(a[['h','k']].drop_duplicates())==9
    for n in (567,568,569):
        rez=pd.read_csv(R/f'krug_{n}/REZ.csv')
        assert rez[rez.period.isin(['full','T2019','extended'])].n.sum()==752043
        for k in (5,22,63):
            hits=[score[n].loc[(p,h,f'H{n}_P{k}')]<={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}[p,h] for p in ['full','T2019'] for h in [1,5,22]]
            assert hits==[False,True,True,False,False,False]
    diag=pd.read_csv(R/'proverka/early_567/diagnostics.csv')
    assert len(diag[diag.branch.eq('T2019') & diag.k.eq(22)])==51
    assert diag.loc[diag.branch.eq('T2019') & diag.k.eq(22),'beta'].eq(0).all()
    assert diag.loc[diag.branch.eq('full') & diag.h.eq(22) & diag.k.eq(22),'beta'].eq(0).sum()==15
    cal=pd.read_csv(R/'early_568/calibration.csv').set_index(['branch','block','h','k'])
    parts=pd.read_csv(R/'proverka/early_569/decomposition.csv').set_index(['branch','h','rule'])
    for branch,year in [('full','2016'),('T2019','2018')]:
        q=v[568].loc[(branch,year,22,22)]
        token(q.diagonal-q.model)
        q=cal.loc[(branch,year,22,22)]
        assert q.brier>q.brier_t
        for k in (5,22,63):
            q=v[569].loc[(branch,year,22,k)]
            assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
        for k in (5,22):
            q=v[569].loc[(branch,year,22,k)]
            assert q.model<q.unbounded and q.model<q.diagonal
    q=cal.loc[('T2019','2018',22,5)]
    assert q.s_count==40 and q.n==3242
    for p in ['full','T2019']:
        token(score[567].loc[(p,22,'H567_P22')]-score[568].loc[(p,22,'H568_P22')])
    token(score[569].loc[('T2019',22,'H569_P63')]-score[152].loc[('T2019',22,'H152_P22')])
    # The published full contrast is baseline-minus-candidate, explicitly signed.
    raw=score[152].loc[('full',22,'H152_P22')]-score[569].loc[('full',22,'H569_P63')]
    assert f'{raw:.6f}'.replace('.',',') in t and raw<0
    joint=pd.read_csv(R/'deep_569/JOINT.csv').set_index(['k','period','h'])
    base=score[152].loc[('T2019',22,'H152_P22')]
    for k in (5,22,63):
        value=base-joint.loc[(k,'T2019',22),'oracle'];token(value);assert value>.310
    token(joint.loc[(5,'T2019',22),'c23'],4)
    scenario=.1*(1.1-1-math.log(1.1))-.05*(1/1.1-1+math.log(1.1));token(scenario)
    assert 'Смеси уровней' in t and 'не ограничены' in t
    assert 'Номинальные p не учитывают' in t and 'отбор семейств' in t
    print('PASS narrative: no early admissions27; zeros51/15; terminal path40/3242; two QLIKE/Brier contrasts; controls; all nine goal patterns; gains/signs; JOINT3 bounds/c23; scenario; both counter statements.')

if __name__ == '__main__': main()
