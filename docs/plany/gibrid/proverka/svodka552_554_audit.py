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
    t = (R/'SVODKA_552_554.md').read_text()
    f = (R/'OTCHET_krugi_552_554.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 552, 553, 554)}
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
    sections = re.findall(r'^### (H(552|553|554)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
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
    base = score[152].loc[('T2019',22,'H152_P22')]
    joint = pd.read_csv(R/'deep_554/JOINT.csv')
    correlations=[]
    for k,target in [(5,.353662),(22,.354263),(63,.354640)]:
        q=joint[joint.period.eq('T2019')&joint.h.eq(22)&joint.k.eq(k)].iloc[0]
        assert format(base-q.oracle,'.6f')==format(target,'.6f')
        correlations.extend([q.c12,q.c13,q.c23])
    assert format(min(correlations),'.3f')=='0.590' and format(max(correlations),'.3f')=='0.879'
    for p,target in [('full',.006684),('full_bez2022',.010570),('extended',.006692),('T2019',.010541)]:
        delta=score[554].loc[(p,22,'H554_P63')]-score[152].loc[(p,22,'H152_P22')]
        assert format(delta,'.6f')==format(target,'.6f')
    q=pd.read_csv(R/'deep_554/SUMMARY.csv').query("rule=='H554_P63' and period=='full' and h==22").iloc[0]
    assert q.rmse>q.rmse0 and q.mae>q.mae0 and format(q.dm0,'.3f')=='1.290' and format(q.dm,'.3f')=='1.194'
    ray=pd.read_csv(R/'early_552/ray.csv');assert ray.sse_P5.lt(ray.sse_E).all()
    v=pd.read_csv(R/'early_552/validation.csv')
    for b,y,target in [('full','2016',.001732),('T2019','2018',.001463)]:
        own=v.query('branch==@b and block==@y and h==22 and k==5').model.item()
        original=v.query('branch==@b and block==@y and h==22 and k==5').diagonal.item()
        assert format(own-original,'.6f')==format(target,'.6f')
    phase=pd.read_csv(R/'early_553/phase.csv');assert format(phase.query("branch=='full' and h==22").regret.item(),'.6f')=='0.000505'
    assert format(phase.query("branch=='T2019' and h==22").regret.item(),'.6f')=='-0.002557'
    val=pd.read_csv(R/'early_554/validation.csv');assert val.model.eq(val.control).all()
    lead=pd.read_csv(R/'early_554/lead.csv');assert lead.available.eq(0).all()
    support=pd.read_csv(R/'deep_554/SUPPORT.csv')
    for h in [1,5,22]:
        q=support[support.period.eq('T2019')&support.h.eq(h)]
        assert q.n.sum()==4284 and q.active.sum()==1989 and q.dates.sum()==117
        assert list(q.dates)==[0,31,41,45]
    print('PASS JOINT/deltas/errors/DM and early SSE,choice-regret,zero-support;T2019active1989')
    import hashlib
    ledger=pd.read_csv(R/'g006/knowledge/EARLY_552_554.csv',float_precision='round_trip')
    assert len(ledger)==492 and ledger.attempts.eq(1).all() and ledger.openings.eq(0).all()
    assert not ledger.duplicated(['round','branch','block','h','k','field']).any()
    assert ledger.groupby('round').size().to_dict()=={552:168,553:162,554:162}
    for source,q in ledger.groupby('source'):
        path=R/source;assert path.parent.name in ['early_552','early_553','early_554']
        assert q.sha256.nunique()==1 and hashlib.sha256(path.read_bytes()).hexdigest()==q.sha256.iloc[0]
        raw=pd.read_csv(path,float_precision='round_trip')
        for row in q.itertuples():
            keys=['branch','h'] if row.field=='q_norm' else ['branch','block','h','k']
            mask=pd.Series(True,index=raw.index)
            for k in keys:mask &= raw[k].eq(getattr(row,k))
            assert mask.sum()==1 and raw.loc[mask,row.field].item()==row.value
            if row.field=='q_norm':assert row.k==63 and row.block==('2016' if row.branch=='full' else '2018')
    attempts=[x for x in read(R/'POPYTKI.csv') if int(x['krug'])<=554]
    opens=[x for x in read(R/'OTKRYTIYA.csv') if int(x['krug'])<=554]
    assert len(attempts)==22851 and [int(x['nomer']) for x in attempts]==list(range(1,22852))
    assert {p:(len({x['pravilo'] for x in opens if x['period']==p}),sum(x['period']==p for x in opens)) for p in ['full','T2019']}=={'full':(1991,5993),'T2019':(1930,5811)}
    assert 390+492==882 and 22851+160+3+882==23896 and 1930+3+3==1936 and 5811+3+24==5838
    assert format(.05*(1.2-1-math.log(1.2))-.04*(1/1.2-1+math.log(1.2)),'.6f')=='0.000258'
    width=max(len(line) for block in re.findall(r'```\n(.*?)```',f,re.S) for line in block.splitlines());assert width<=60
    print('PASS492early entries/exact source values/SHA/no openings;ledgers22851,23896,1991/1936,5993/5838;width',width)


if __name__=='__main__':main()
