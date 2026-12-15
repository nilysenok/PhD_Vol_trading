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
    t = (R/'SVODKA_555_557.md').read_text()
    f = (R/'OTCHET_krugi_555_557.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 555, 556, 557)}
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
    sections = re.findall(r'^### (H(555|556|557)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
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
    # Narrative bindings below use published aggregates only.
    base=score[152].loc[('T2019',22,'H152_P22')]
    joint=pd.read_csv(R/'deep_557/JOINT.csv')
    ideals=[];correlations=[]
    for k in [5,22,63]:
        q=joint[joint.period.eq('T2019')&joint.h.eq(22)&joint.k.eq(k)].iloc[0]
        ideals.append(base-q.oracle);correlations.extend([q.c12,q.c13,q.c23])
        assert format(base-q.oracle,'.6f')=={5:'0.351301',22:'0.351288',63:'0.351211'}[k]
    assert format(min(ideals)-.310,'.6f')=='0.041211'
    matched=joint[joint.period.eq('T2019')&joint.h.eq(22)]
    assert format(matched.c12.min(),'.3f')=='0.885' and format(matched.c12.max(),'.3f')=='0.890'
    assert format(matched.c23.min(),'.3f')=='0.290' and format(matched.c23.max(),'.3f')=='0.293'
    print('Published JOINT ideal choices',*[format(v,'.6f') for v in ideals],
          'correlation range',format(min(correlations),'.3f'),format(max(correlations),'.3f'))
    pair=pd.read_csv(R/'early_555/pair.csv')
    dec=pd.read_csv(R/'early_555/decomposition.csv').set_index(['branch','h','rule'])
    for branch,n,active in [('full',3910,2839),('T2019',3944,2788)]:
        q=pair[pair.branch.eq(branch)&pair.h.eq(22)]
        assert q.n.sum()==n and q.active.sum()==active
        for rule in ['P5','P22','P63']:
            assert dec.loc[(branch,22,rule),'personal']>dec.loc[(branch,22,'I'),'personal']
    v=pd.read_csv(R/'early_556/validation.csv')
    u=pd.read_csv(R/'early_556/unbounded.csv')
    for branch,year in [('full','2016'),('T2019','2018')]:
        for h in [1,5,22]:
            own=v.query('branch==@branch and block==@year and h==@h and k==22').model.item()
            plain=u.query('branch==@branch and block==@year and h==@h and k==22').loss.item()
            assert own>plain
    calendar=pd.read_csv(R/'early_557/calendar.csv')
    for branch in ['full','T2019']:
        q=calendar[calendar.branch.eq(branch)&calendar.h.eq(22)]
        assert len(q)==17 and q.brier_p.mean()<q.brier_q.mean()
        assert q.qx.eq(0).all() and q.px.eq(0).all()
    for p,target in [('full',.001275),('full_bez2022',.001937),('extended',.001302),('T2019',.007302)]:
        delta=score[557].loc[(p,22,'H557_P63')]-score[152].loc[(p,22,'H152_P22')]
        assert format(delta,'.6f')==format(target,'.6f')
    delta=score[557].loc[('T2019',22,'H557_P22')]-score[556].loc[('T2019',22,'H556_P22')]
    assert format(delta,'.6f')=='-0.000031'
    group=pd.read_csv(R/'deep_557/GROUPS.csv')
    q=group[group.rule.eq('H557_P22')&group.period.eq('T2019')&group.h.eq(22)&group.axis.eq('shock')]
    assert q.loc[q.key.ne('rest'),'n'].sum()==114 and q.loc[q.key.eq('rest'),'n'].item()==4170
    d=pd.read_csv(R/'deep_557/DELTA_GROUPS.csv')
    q=d[d.rule.eq('H557_P22')&d.period.eq('T2019')&d.h.eq(22)&d.axis.eq('shock')]
    assert format(q.loc[q.key.ne('rest'),'dq'].sum(),'.6f')=='-0.011281'
    assert format(q.loc[q.key.eq('rest'),'dq'].item(),'.6f')=='0.011249'
    q=pd.read_csv(R/'deep_557/SUMMARY.csv').query("rule=='H557_P63' and period=='full' and h==22").iloc[0]
    assert q.rmse>q.rmse0 and q.mae>q.mae0
    assert format(q.dm0,'.3f')=='1.290' and format(q.dm,'.3f')=='1.224'
    assert format(-.05-math.log(.95),'.6f')=='0.001293'
    # The published bound is conservatively rounded upward to six decimals.
    assert -.05-math.log(.95) <= .001294
    print('PASS555coverage/personal;556sixcontrols;557calendar/zero-interaction/tail contrast/deltas/DM/scenario')
    import hashlib
    ledger=pd.read_csv(R/'g006/knowledge/EARLY_555_557.csv',float_precision='round_trip')
    assert len(ledger)==486 and ledger.attempts.eq(1).all() and ledger.openings.eq(0).all()
    assert not ledger.duplicated(['round','branch','block','h','k','field']).any()
    assert ledger.groupby('round').size().to_dict()=={555:162,556:162,557:162}
    assert ledger.field.eq('loss').all()
    for source,q in ledger.groupby('source'):
        path=R/source
        assert source in [f'early_{n}/unbounded.csv' for n in [555,556,557]]
        assert q.sha256.nunique()==1 and hashlib.sha256(path.read_bytes()).hexdigest()==q.sha256.iloc[0]
        raw=pd.read_csv(path,float_precision='round_trip')
        assert len(raw)==162
        for row in q.itertuples():
            mask=pd.Series(True,index=raw.index)
            for k in ['branch','block','h','k']:mask &= raw[k].eq(getattr(row,k))
            assert mask.sum()==1 and raw.loc[mask,'loss'].item()==row.value
    attempts=[x for x in read(R/'POPYTKI.csv') if int(x['krug'])<=557]
    opens=[x for x in read(R/'OTKRYTIYA.csv') if int(x['krug'])<=557]
    assert len(attempts)==22959 and [int(x['nomer']) for x in attempts]==list(range(1,22960))
    assert {p:(len({x['pravilo'] for x in opens if x['period']==p}),sum(x['period']==p for x in opens)) for p in ['full','T2019']}=={'full':(2000,6020),'T2019':(1939,5838)}
    assert 882+486==1368 and 22959+160+3+1368==24490 and 1939+3+3==1945 and 5838+3+24==5865
    width=max(len(line) for block in re.findall(r'```\n(.*?)```',f,re.S) for line in block.splitlines());assert width<=60
    print('PASS486early entries/exact values/SHA/no openings;ledgers22959,24490,2000/1945,6020/5865;width',width)
    for n in [555,556]:assert (R/f'proverka/VERDIKT_{n}.md').exists()
    print('Status557: numerical verdict present=',(R/'proverka/VERDIKT_557.md').exists(),
          '; aggregate audit does not replace reconstruction')


if __name__=='__main__':main()
