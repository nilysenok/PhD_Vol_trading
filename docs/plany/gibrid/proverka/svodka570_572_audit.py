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
    p = R/'g006/knowledge/EARLY_570_572.csv'
    e = pd.read_csv(p, float_precision='round_trip')
    keys = ['round', 'branch', 'block', 'h', 'k', 'field', 'source']
    assert len(e) == 810 and not e.duplicated(keys).any()
    assert e.attempts.eq(1).all() and e.openings.eq(0).all()
    assert e.groupby(['round', 'field']).size().to_dict() == {
        (570, 'loss'):162, (571, 'loss'):162, (572, 'brier'):162,
        (572, 'brier_t'):162, (572, 'loss'):162}
    expected = {f'early_{n}/unbounded.csv' for n in (570,571,572)} | {'early_572/calibration.csv'}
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
    assert e.loc[e.field.str.startswith('brier'),'value'].between(0,2).all()
    labels = ['552_554','555_557','558_560','561_563','564_566','567_569','570_572']
    total = 390 + sum(pd.read_csv(R/f'g006/knowledge/EARLY_{label}.csv',usecols=['attempts']).attempts.sum() for label in labels)
    assert total == 4716
    print('PASS EARLY: 810 exact values = 486 loss + 162 Brier + 162 Brier control; 4 source SHAs; no outcome openings.')
    print('PASS cumulative additional early attempts: 4716 (390 preceding entries anchored in preceding audit).')
    return int(total)

def check_ledgers(early):
    a = pd.read_csv(R/'POPYTKI.csv'); a = a[a.krug.le(572)]
    o = pd.read_csv(R/'OTKRYTIYA.csv'); o = o[o.krug.le(572)]
    assert a.krug.max() == 572, 'Final main ledger through 572 not yet published'
    assert len(a) == 23499 and a.nomer.tolist() == list(range(1,23500))
    counts = {p:(o[o.period.eq(p)].pravilo.nunique(),int(o.period.eq(p).sum())) for p in ['full','T2019']}
    assert counts == {'full':(2045,6155),'T2019':(1984,5973)}, counts
    tail = o.iloc[-1]
    assert tuple(tail[['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019']]) == (2045,1984,6155,5973)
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
    r12=pd.read_csv(reserve/'r12/out/R12_EARLY_LEDGER.csv')
    assert len(r12)==1068 and r12.attempts.sum()==702
    assert r12.full_openings.sum()==r12.test2019_openings.sum()==0
    assert not r12.duplicated(['branch','block','h','kind','rule','ticker']).any()
    assert len(a)+early+old+r9.attempts.sum()+r10a.attempts.sum()+r10b.attempts.sum()+r11.attempts.sum()+r12.attempts.sum() == 29516
    assert counts['T2019'][0]+3+3+1+3 == 1994
    assert counts['T2019'][1]+3+24+12+24 == 6036
    print('PASS main23499; pairs2045/1984,numbers6155/5973; extra4716+163+432+1+3+702; all29516,pairs2045/1994,numbers6155/6036.')

def check_texts():
    t = (R/'SVODKA_570_572.md').read_text()
    f = (R/'OTCHET_krugi_570_572.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 570, 571, 572)}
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
    sections = re.findall(r'^### (H(570|571|572)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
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
        har=b[b.pravilo.eq(name)&b.period.eq('full')&b.benchmark.eq('harj')].sort_values('p2')
        running=0.
        for j,row in enumerate(har.itertuples()):
            running=max(running,min(1.,(3-j)*row.p2))
            assert math.isclose(running,row.p2_holm3_harj,abs_tol=1e-14,rel_tol=1e-12)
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
    assert [sum(row[j] for row in level_rows) for j in range(4)]==[1,1,0,0]
    print('PASS 81 goal/fact/delta/status rows,135 p/Holm cells,9 stage rows,6 minima;stage counts1/1/0/0')
    width=max(len(line) for block in re.findall(r'```\n(.*?)```',f,re.S) for line in block.splitlines());assert width<=60
    print('PASS published baseline,81 candidate rows,135 p/Holm cells,9 stages,6 minima; width',width)
    check_narrative(t, f, score)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--early-only',action='store_true'); args=parser.parse_args()
    mixed_equal(pd.Series(['7','none_kept',None]),pd.Series(['7.0','none_kept',None]))
    try:mixed_equal(pd.Series(['7']),pd.Series(['7.1']))
    except AssertionError:pass
    else:raise AssertionError('Changed mixed number must fail')
    early=check_early()
    if not args.early_only:
        check_ledgers(early)
        check_texts()
        for n in (570,571,572):
            path=R/f'proverka/VERDIKT_{n}.md';text=path.read_text()
            assert 'PASS' in text and re.search(r'0\s*(?:из|/)\s*9',text)
        for name in ['SVODKA_570_572.md','OTCHET_krugi_570_572.md','g006/knowledge/EARLY_570_572.csv']:
            print('SHA256',name,hashlib.sha256((R/name).read_bytes()).hexdigest())
        print('PASS primary independent verdicts570/571/572 now complete; no new forecast audit.')

def check_narrative(t, f, score):
    joined=' '.join(t.split());footer=' '.join(f.split())
    assert '23499 попыток, 2045/1984 пар и 6155/5973 чисел' in joined
    assert '29516 попыток, 2045/1994 пар и 6155/6036 чисел' in joined
    assert '4716 ранних контролей' in joined and '486 контролей V и 324 оценки Brier' in joined
    assert 'К концу круга 572 учтено 23499 попыток' in footer
    assert '2045 и 1984 пар, 6155 и 5973 чисел' in footer
    def token(v,d=6):
        x=f'{v:.{d}f}'.replace('.',',').replace('-','−')
        assert x in t.replace('-','−'),x
    validation={n:pd.read_csv(R/f'proverka/early_{n}/validation.csv',float_precision='round_trip').set_index(['branch','block','h','k']) for n in (570,571,572)}
    for n in (570,571):
        a=pd.read_csv(R/f'proverka/ADMISSION_{n}.csv');assert len(a)==9 and not a.passed.any()
    a=pd.read_csv(R/'proverka/ADMISSION_572.csv');assert len(a)==18 and not a['pass'].any() and len(a[['h','k']].drop_duplicates())==9
    for n in (570,571,572):
        rez=pd.read_csv(R/f'krug_{n}/REZ.csv');assert rez[rez.period.isin(['full','T2019','extended'])].n.sum()==752043
        for k in (5,22,63):
            hits=[score[n].loc[(p,h,f'H{n}_P{k}')]<=G[p][h] for p in ['full','T2019'] for h in [1,5,22]]
            assert hits==[False,True,True,False,False,False]
    for branch,year in [('full','2016'),('T2019','2018')]:
        q=validation[570].loc[(branch,year,22,22)];assert q.model>q.unbounded
        q=validation[571].loc[(branch,year,22,22)];assert q.model>q.unbounded
        q=validation[572].loc[(branch,year,22,22)];token(q.diagonal-q.model)
    p=pd.read_csv(R/'krug_570/DM_BENCHMARKS.csv',float_precision='round_trip')
    p=p[p.period.eq('full')&p.h.eq(1)&p.pravilo.eq('H570_P5')&p.benchmark.eq('harj')];assert len(p)==1;token(p.p2.iloc[0])
    groups=pd.read_csv(R/'deep_571/DELTA_GROUPS.csv',float_precision='round_trip')
    g=groups[groups.period.eq('T2019')&groups.h.eq(22)&groups.rule.eq('H571_P22')]
    assert g[g.axis.eq('month')].dq.lt(0).sum()==11
    assert g[g.axis.eq('ticker')].dq.lt(0).sum()==14
    token(score[570].loc[('T2019',22,'H570_P22')]-score[571].loc[('T2019',22,'H571_P22')])
    cal=pd.read_csv(R/'early_572/calibration.csv',float_precision='round_trip').set_index(['branch','block','h','k'])
    for branch,year in [('full','2016'),('T2019','2018')]:
        q=cal.loc[(branch,year,22,22)];assert bool(q.brier<q.brier_t)==(branch=='T2019')
    for per in ['full','T2019']:
        v=score[152].loc[(per,22,'H152_P22')]-score[572].loc[(per,22,'H572_P63')]
        token(abs(v));assert (v>0)==(per=='full')
    joint=pd.read_csv(R/'deep_572/JOINT.csv',float_precision='round_trip').set_index(['k','period','h'])
    base=score[152].loc[('T2019',22,'H152_P22')]
    for k in (5,22,63):v=base-joint.loc[(k,'T2019',22),'oracle'];token(v);assert v>.310
    token(joint.loc[(5,'T2019',22),'c13'],4)
    scenario=.1*(1.1-1-math.log(1.1))-.05*(1/1.1-1+math.log(1.1));token(scenario)
    assert 'Частоты сценарные' in joined and scenario<.081451
    check_r12(token)
    print('PASS narrative:27 no admissions; all nine goal patterns; two P22/F failures; month11/name14;572 QLIKE/Brier;gain signs;JOINT3/c13;scenario;counter statements.')

def mixed_equal(a,b):
    # CSV's mixed value column can render a numeric count as 7 or 7.0.
    av,bv=pd.to_numeric(a,errors='coerce'),pd.to_numeric(b,errors='coerce')
    assert av.notna().equals(bv.notna())
    pd.testing.assert_series_equal(av,bv,check_dtype=False,check_exact=False,atol=1e-14,rtol=1e-12)
    pd.testing.assert_series_equal(a[av.isna()].fillna(''),b[bv.isna()].fillna(''))

def check_r12(token):
    q=pd.read_csv(R/'g006/reserve/r12/out/R12_EARLY_LEDGER.csv',float_precision='round_trip')
    d=pd.read_csv(R/'g006/reserve/r12/out/decision.csv',float_precision='round_trip')
    assert len(q)==1068 and q.attempts.sum()==702 and q.full_openings.eq(0).all() and q.test2019_openings.eq(0).all()
    assert 'PASS независимого пересчёта. Допуск 0 из 3' in (R/'g006/checks/r12/VERDIKT.md').read_text()
    keys=['branch','block','h','rule','kind','ticker']
    independent=pd.read_csv(R/'g006/checks/r12/aligned_ledger.csv',float_precision='round_trip')
    def keyed(frame):
        frame=frame.copy();frame.ticker=frame.ticker.fillna('');return frame.set_index(keys).sort_index()
    lhs,rhs=keyed(q),keyed(independent)
    common=list(rhs.columns);pd.testing.assert_frame_equal(lhs[common],rhs[common],check_dtype=False,check_exact=False,atol=1e-14,rtol=1e-12)
    criteria=pd.read_csv(R/'g006/checks/r12/criteria.csv',float_precision='round_trip')
    assert len(d)==len(criteria)==387
    dk=['branch','block','h','mechanism','test']
    dl,dr=d.set_index(dk).sort_index(),criteria.set_index(dk).sort_index()
    pd.testing.assert_index_equal(dl.index,dr.index)
    pd.testing.assert_series_equal(dl.status,dr.status)
    mixed_equal(dl.value,dr.value)
    admit=d[d.test.eq('admission')];assert len(admit)==3 and pd.to_numeric(admit.value).eq(0).all() and admit.status.eq('fail').all()
    outer=q[q.block.isin(['2016','2018'])&q.kind.eq('contrast')].set_index(['branch','rule'])
    a=outer.loc[('E2016','A/U')];token(a.K);token(a.J);assert a.K>0 and a.J<0
    b=outer.loc[('E2018','A/U')];token(b.m17);assert b.m17>0 and b.changed==3
    assert q.loc[q.kind.eq('loss'),'attempts'].eq(1).all() and q.loc[~q.kind.eq('loss'),'attempts'].eq(0).all()
    print('PASS R12:1068 aligned ledger records,387 criteria;702 attempts;0 openings;0/3 admission;K2016/J2016/AU2018/3 changed names.')

if __name__ == '__main__':main()
