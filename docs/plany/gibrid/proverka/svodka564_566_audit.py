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
    t = (R/'SVODKA_564_566.md').read_text()
    f = (R/'OTCHET_krugi_564_566.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 564, 565, 566)}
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
    sections = re.findall(r'^### (H(564|565|566)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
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
    assert [sum(row[j] for row in level_rows) for j in range(4)]==[3,8,0,0]
    print('PASS 81 goal/fact/delta/status rows,135 p/Holm cells,9 stage rows,6 minima;stage counts3/8/0/0')
    width=max(len(line) for block in re.findall(r'```\n(.*?)```',f,re.S) for line in block.splitlines());assert width<=60
    print('PASS published baseline,81 candidate rows,135 p/Holm cells,9 stages,6 minima; width',width)
    narrative_and_ledgers(t,score)



def narrative_and_ledgers(t,score):
    import hashlib
    def token(x,d=6):
        value=f'{x:.{d}f}'.replace('.',',').replace('-','−')
        assert value in t.replace('-','−'),value
    line=' '.join(t.split())
    admissions={}
    for n in (564,565,566):
        admissions[n]=pd.read_csv(R/f'proverka/ADMISSION_{n}.csv')
        assert len(admissions[n])==9 and not admissions[n].passed.any()
        rez=pd.read_csv(R/f'krug_{n}/REZ.csv')
        assert rez[rez.period.isin(['full','T2019','extended'])].n.sum()==752043
        for k in (5,22,63):
            hits=[score[n].loc[(p,h,f'H{n}_P{k}')]<={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}[p,h] for p in ['full','T2019'] for h in [1,5,22]]
            assert hits==[False,True,True,False,False,False]
    v={n:pd.read_csv(R/f'proverka/early_{n}/validation.csv').set_index(['branch','block','h','k']) for n in (564,565,566)}
    for k in (5,22,63):
        diffs=[v[564].loc[(b,y,22,k),'model']-v[564].loc[(b,y,22,k),'unbounded'] for b,y in [('full','2016'),('T2019','2018')]]
        assert diffs[0]*diffs[1]<0
        s=score[564]
        assert all(s.loc[(p,h,f'H564_P{k}')]<BEST[p][h] for p in ('full','T2019') for h in (1,5,22))
    x=v[564].loc[('T2019','2018',22,63)];token(x.v0-x.model);token(x.unbounded-x.model)
    for b,y in [('full','2016'),('T2019','2018')]:
        q=v[565].loc[(b,y,22,5)];token(q.diagonal-q.model)
        q=v[565].loc[(b,y,1,5)];assert q.model>q.unbounded
        q=v[566].loc[(b,y,22,22)];token(q.unbounded-q.model)
    a=admissions[566].set_index(['h','k'])
    assert a.loc[(22,22),'T2019_positive']==7
    assert a.loc[(22,22),'full_quarters']==a.loc[(22,22),'T2019_quarters']==0
    base=score[152].loc[('T2019',22,'H152_P22')]
    joint=pd.read_csv(R/'deep_566/JOINT.csv').set_index(['k','period','h'])
    token(joint.loc[(63,'T2019',22),'c13'],4)
    for k in (5,22,63):
        value=base-joint.loc[(k,'T2019',22),'oracle'];token(value);assert value>.310
    for period in ('full','full_bez2022','T2019'):
        value=score[566].loc[(period,22,'H566_P63')]-score[152].loc[(period,22,'H152_P22')]
        assert (value<0)==(period=='full');token(abs(value))
    assert 'не ограничивает' in t and 'смешение уровней' in t
    assert 'Холм 9' in t and 'трём моделям и трём горизонтам' in t
    assert 'многократное изучение этих же лет' in t
    scenario=.01*(1.25-1-math.log(1.25))-.005*(1/1.25-1+math.log(1.25));token(scenario)
    def ledger_upto(name):
        lines=[]
        with (R/name).open() as stream:
            header=stream.readline()
            for row in stream:
                prefix=row.split(',',2)
                if len(prefix)>1 and int(prefix[1])<=566:lines.append(row)
        return list(csv.DictReader(io.StringIO(header+''.join(lines))))
    attempts=ledger_upto('POPYTKI.csv');opens=ledger_upto('OTKRYTIYA.csv')
    assert len(attempts)==23283 and [int(x['nomer']) for x in attempts]==list(range(1,23284))
    counts={p:(len({x['pravilo'] for x in opens if x['period']==p}),sum(x['period']==p for x in opens)) for p in ['full','T2019']}
    assert counts=={'full':(2027,6101),'T2019':(1966,5919)}
    assert 'Основной реестр 23283 попытки, 2027/1966 пар, 6101/5919 чисел' in line
    footer=' '.join((R/'OTCHET_krugi_564_566.md').read_text().split())
    assert 'К концу круга 566 учтено 23283 попыток' in footer
    assert 'для full и теста 2019 открыто 2027 и 1966 пар, 6101 и 5919 чисел' in footer.lower()
    early=pd.read_csv(R/'g006/knowledge/EARLY_564_566.csv',float_precision='round_trip')
    assert len(early)==486 and early.groupby('round').size().to_dict()=={564:162,565:162,566:162}
    assert early.attempts.eq(1).all() and early.openings.eq(0).all() and set(early.field)=={'loss'}
    assert not early.duplicated(['round','branch','block','h','k','source']).any()
    assert set(early.source)=={f'early_{n}/unbounded.csv' for n in (564,565,566)}
    for source,q in early.groupby('source'):
        path=R/source
        assert q.sha256.nunique()==1 and hashlib.sha256(path.read_bytes()).hexdigest()==q.sha256.iloc[0]
        raw=pd.read_csv(path,float_precision='round_trip').set_index(['branch','block','h','k'])
        assert raw.index.is_unique and len(raw)==162
        for row in q.itertuples():assert raw.loc[(row.branch,row.block,row.h,row.k),'loss']==row.value
    # 390 pre552 early controls were independently anchored in the preceding audits.
    older=sum(len(pd.read_csv(R/f'g006/knowledge/EARLY_{label}.csv',usecols=['attempts'])) for label in ['552_554','555_557','558_560','561_563'])
    assert 390+older+len(early)==3096
    reserve=R/'g006/reserve';r1=pd.read_csv(reserve/'r1/registry.csv');r2=pd.read_csv(reserve/'r2/registry.csv')
    nr=len(r1)+len(r2)+sum(pd.read_csv(reserve/f'r{j}/registry.csv').kind.eq('new').sum() for j in [3,4,5,6])+pd.read_csv(reserve/'r7/out/registry.csv').attempt.sum()
    assert nr==160
    r9=pd.read_csv(reserve/'r9/out/registry.csv');assert r9.attempts.sum()==3 and r9.pairs.sum()==3 and r9.diagnostic_numbers.sum()==24
    assert len(r1)==3 and r1.period.eq('T2019').all() and r1.h.eq(22).all()
    assert r9.full.eq(0).all() and r9.forecast.eq(0).all()
    # Read only canonical final R10A ledger; correction exports are not new attempts.
    final=reserve/'r10a/out/3387e0e50dfc_20261215T011658895738Z_R1_20261215T012101250778Z/R10A_EARLY_LEDGER.csv'
    r10a=pd.read_csv(final,usecols=['kind','attempts','full_openings','test2019_openings'])
    assert len(r10a)==1200 and r10a.attempts.sum()==432
    assert r10a.loc[r10a.kind.eq('loss'),'attempts'].eq(1).all() and r10a.kind.eq('loss').sum()==432
    assert r10a.full_openings.sum()==r10a.test2019_openings.sum()==0
    status=(reserve/'r10a/FINAL_STATUS.md').read_text()
    assert 'Допуск: 0 из 9' in status
    r10b=pd.read_csv(reserve/'r10b/out/register.csv')
    assert len(r10b)==1 and r10b.attempts.sum()==r10b.pairs.sum()==1 and r10b.numbers.sum()==12
    assert r10b.period.eq('T2019').all() and r10b.h.eq(22).all()
    total=len(attempts)+int(nr)+int(r9.attempts.sum())+3096+int(r10a.attempts.sum())+int(r10b.attempts.sum())
    assert total==26975
    assert counts['T2019'][0]+3+3+1==1973 and counts['T2019'][1]+3+24+12==5958
    assert '26975 попыток, 2027/1973 пары, 6101/5958 чисел' in line
    assert '3096 ранними контролями, 163 прежними исследованиями резерва, 432 R10A и одним R10B' in line
    print('PASS 486 exact early values/SHA/no openings;main23283/2027/1966/6101/5919;early3096,reserve163,R10A432,R10B1,total26975/2027/1973/6101/5958')
    print('PASS registered narrative contrasts and JOINT limits;R10A status/ledger and R10B registry only;no reserve bounds or raw panels reopened')

if __name__=='__main__':main()
