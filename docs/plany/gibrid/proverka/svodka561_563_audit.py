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
    t = (R/'SVODKA_561_563.md').read_text()
    f = (R/'OTCHET_krugi_561_563.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 561, 562, 563)}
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
    sections = re.findall(r'^### (H(561|562|563)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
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
        line = re.escape(name)+rf'\s+{beats}/6\s+{hits}/6\s+'+r'\s+'.join(r'\+' if v else '−' for v in levels)
        assert re.search(line, f)
    for label, per in [('full', 'full'), ('2019', 'T2019')]:
        q = re.search(r'^'+label+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)\s*\n\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)', t, re.M)
        assert q
        win = [min(candidates, key=lambda x: score[x[0]].loc[(per, h, x[1])]) for h in (1, 5, 22)]
        assert list(q.groups()) == [f'{score[n].loc[(per,h,name)]:.6f}'.replace('.', ',') for h, (n, name) in zip((1, 5, 22), win)]+[name for n, name in win]
    print('PASS 81 goal/fact/delta/status rows,135 p/Holm cells,9 stage rows,6 minima')
    width=max(len(line) for block in re.findall(r'```\n(.*?)```',f,re.S) for line in block.splitlines());assert width<=60
    print('PASS published baseline,81 candidate rows,135 p/Holm cells,9 stages,6 minima; width',width)
    narrative_and_ledgers(t,score)



def narrative_and_ledgers(t,score):
    import hashlib
    def token(x,d=6):
        value=f'{x:.{d}f}'.replace('.',',').replace('-','−')
        assert value in t.replace('-','−'),value
    # The published row-selection bound, already independently checked in JOINT563.
    base=score[152].loc[('T2019',22,'H152_P22')]
    joint=pd.read_csv(R/'deep_563/JOINT.csv').set_index(['k','period','h'])
    for k in [5,22,63]:token(base-joint.loc[(k,'T2019',22),'oracle'])
    assert 'Смеси и новый сигнал этим расчётом не ограничены' in t
    assert 'четырёх индексов' in t
    for n in [561,562,563]:
        admission=pd.read_csv(R/f'proverka/ADMISSION_{n}.csv')
        assert len(admission)==9 and not admission.passed.any()
        for k in [5,22,63]:
            hits=[score[n].loc[(p,h,f'H{n}_P{k}')]<={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}[p,h] for p in ['full','T2019'] for h in [1,5,22]]
            assert hits==[False,True,True,False,False,False]
    a=pd.read_csv(R/'proverka/ADMISSION_561.csv')
    assert ((a[a.h.eq(22)].full_signs<9)|(a[a.h.eq(22)].T2019_signs<9)).all()
    q=pd.read_csv(R/'deep_561/DELTA_GROUPS.csv',dtype={'key':str})
    q=q[q.period.eq('T2019')&q.h.eq(22)&q.rule.eq('H561_P22')&q.axis.eq('month')]
    assert q.dq.sum()<0 and q.loc[q.key.ne('2019-12'),'dq'].sum()>0
    v=pd.read_csv(R/'proverka/early_562/validation.csv').set_index(['branch','block','h','k'])
    for b,y in [('full','2016'),('T2019','2018')]:
        z=v.loc[(b,y,22,22)];token(z.model-z.diagonal)
        z=v.loc[(b,y,22,63)];assert z.model>z.unbounded
    token(score[561].loc[('T2019',22,'H561_P22')]-score[562].loc[('T2019',22,'H562_P63')])
    diag=pd.read_csv(R/'proverka/early_563/diagnostics.csv');assert diag.violations.sum()==2 and diag.changed5.sum()==2
    for _,q in diag.groupby(['branch','h']):assert q.score_p.sum()>q.score_v.sum()
    token(score[152].loc[('full',22,'H152_P22')]-score[563].loc[('full',22,'H563_P63')])
    token(score[563].loc[('T2019',22,'H563_P63')]-score[152].loc[('T2019',22,'H152_P22')])
    assert 'две вспомогательные суммы' in t and 'остались за пределами допуска' in t
    assert 'Холм 9 объединяет три модели и три горизонта' in t
    assert 'Просмотры истории ограничивают смысл номинальных p' in t
    scenario=.1*(1.1-1-math.log(1.1))-.05*(1/1.1-1+math.log(1.1));token(scenario)
    # Full and 2019 new-family counters: filter before materializing any later rounds.
    def ledger_upto(name):
        lines=[]
        with (R/name).open() as stream:
            header=stream.readline()
            for line in stream:
                prefix=line.split(',',2)
                if len(prefix)>1 and int(prefix[1])<=563:lines.append(line)
        return list(csv.DictReader(io.StringIO(header+''.join(lines))))
    attempts=ledger_upto('POPYTKI.csv');opens=ledger_upto('OTKRYTIYA.csv')
    assert len(attempts)==23175 and [int(x['nomer']) for x in attempts]==list(range(1,23176))
    counts={p:(len({x['pravilo'] for x in opens if x['period']==p}),sum(x['period']==p for x in opens)) for p in ['full','T2019']}
    assert counts=={'full':(2018,6074),'T2019':(1957,5892)}
    line=' '.join(t.split())
    assert 'Основной реестр 23175 попыток, 2018/1957 пар, 6074/5892 чисел' in line
    # All newly added early observations come only from the registered V,U,K exports.
    early=pd.read_csv(R/'g006/knowledge/EARLY_561_563.csv',float_precision='round_trip')
    assert len(early)==594 and early.groupby('round').size().to_dict()=={561:162,562:162,563:270}
    assert early.attempts.eq(1).all() and early.openings.eq(0).all() and set(early.field)=={'loss','extra'}
    assert not early.duplicated(['round','branch','block','h','k','source']).any()
    sources={f'early_{n}/unbounded.csv' for n in [561,562,563]}|{'early_563/extra.csv'}
    assert set(early.source)==sources
    for source,q in early.groupby('source'):
        assert q.field.eq('extra' if source.endswith('extra.csv') else 'loss').all()
        path=R/source;assert q.sha256.nunique()==1 and hashlib.sha256(path.read_bytes()).hexdigest()==q.sha256.iloc[0]
        raw=pd.read_csv(path,float_precision='round_trip').set_index(['branch','block','h','k'])
        assert len(raw)==(108 if source.endswith('extra.csv') else 162)
        for row in q.itertuples():assert raw.loc[(row.branch,row.block,row.h,row.k),'loss']==row.value
    # Earlier 390 are the already checked pre552 controls; older ledgers remain counts only.
    earlier=sum(len(pd.read_csv(R/f'g006/knowledge/EARLY_{label}.csv',usecols=['attempts'])) for label in ['552_554','555_557','558_560'])
    assert earlier==2016-390 and 390+earlier+len(early)==2610
    reserve=R/'g006/reserve';r1=pd.read_csv(reserve/'r1/registry.csv');r2=pd.read_csv(reserve/'r2/registry.csv')
    nr=len(r1)+len(r2)+sum(pd.read_csv(reserve/f'r{j}/registry.csv').kind.eq('new').sum() for j in [3,4,5,6])+pd.read_csv(reserve/'r7/out/registry.csv').attempt.sum()
    assert nr==160
    r9=pd.read_csv(reserve/'r9/out/registry.csv');assert r9.attempts.sum()==3 and r9.pairs.sum()==3 and r9.diagnostic_numbers.sum()==24
    assert len(r1)==3 and r1.period.eq('T2019').all()
    total=len(attempts)+int(nr)+int(r9.attempts.sum())+2610;assert total==25948
    assert 'контролями 25948 попыток, 2018/1963 пар, 6074/5919 чисел' in line
    assert counts['T2019'][0]+3+3==1963 and counts['T2019'][1]+3+24==5919
    assert 'R10A учитывается отдельно после своего допуска' in t
    # No R10A outcome or registry is read in this checker.
    print('PASS 594 exact early values/SHA/no openings;main23175/2018/1957/6074/5892;reserve163,early2610,total25948/2018/1963/6074/5919;R10Aexcluded;registered narrative bound')

if __name__=='__main__':main()
