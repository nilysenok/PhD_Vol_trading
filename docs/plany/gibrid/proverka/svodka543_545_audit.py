"""Bind published 543–545 prose/tables to existing aggregates; no forecast readers."""
from pathlib import Path
from decimal import Decimal
import csv
import math
import re

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
GOALS={'full':{1:.292,5:.469,22:.678},'T2019':{1:.207,5:.293,22:.310},'extended':{1:.292,5:.469,22:.678}}
BEST={'full':{1:.3598,5:.6255,22:.8010},'T2019':{1:.2676,5:.3711,22:.3969}}


def russian(x,d=6):return f'{x:.{d}f}'.replace('.',',').replace('-','−')
def load_score(n):return pd.read_csv(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).sort_index()


def published_rows(filename,max_round=545):
    # Read ledger identifiers/counters only; no unrelated stored model scores.
    with (ROOT/filename).open() as f:
        return [{k:v for k,v in row.items() if k!='m17'} for row in csv.DictReader(f) if int(row['krug'])<=max_round]


def main():
    text=(ROOT/'SVODKA_543_545.md').read_text();report=(ROOT/'OTCHET_krugi_543_545.md').read_text()
    assert text.strip() in report
    score={n:load_score(n) for n in (152,543,544,545)}
    base=score[152];baseline='H152_P22'
    # Six baseline facts, goals, differences and statuses.
    rows=re.findall(r'^(full|2019)\s+(1|5|22)\s+([0-9,]+)\s+([0-9,]+)\s+([+−][0-9,]+)\s+(да|выше)\s*$',text,re.M)
    assert len(rows)==6
    for period,h,target,value,delta,hit in rows:
        period='T2019' if period=='2019' else period;h=int(h)
        g=GOALS[period][h];v=base.loc[(period,h,baseline),'m17']
        assert target==russian(g,3) and value==russian(v)
        assert delta.replace('−','-')==f'{v-g:+.6f}'.replace('.',',')
        assert hit==('да' if v<=g else 'выше')
    for label,period in [('По 03.02.2026','extended'),('Без 2022','full_bez2022')]:
        line=re.search(r'^'+re.escape(label)+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)\s*$',text,re.M)
        assert line and list(line.groups())==[russian(base.loc[(period,h,baseline),'m17']) for h in (1,5,22)]
    bench=pd.read_csv(ROOT/'krug_152/DM_BENCHMARKS.csv');bench=bench[bench.benchmark.eq('harj')&bench.pravilo.eq(baseline)].set_index(['period','h']).sort_index()
    p_rows=re.findall(r'^\s*(1|5|22)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s*$',text,re.M)
    assert len(p_rows)==3
    for h,p,h3,h9,without in p_rows:
        h=int(h);b=bench.loc[('full',h)]
        assert [p,h3,h9]==[russian(v,5) for v in (b.p2,b.p2_holm3_harj,b.p2_holm9)]
        v=bench.loc[('full_bez2022',h),'p2']
        expected=f'{v:.2e}'.replace('.',',').replace('-','−') if v<1e-4 else russian(v,5)
        assert without==expected
    print('PASS baseline12M17/6goals/6deltas/6statuses/15p-Holm cells')
    candidates=[]
    for n in (543,544,545):
        for k in (5,22,63):
            name=f'H{n}_P{k}'
            hits=sum(score[n].loc[('full',h,name),'m17']<=GOALS['full'][h] for h in (1,5,22))
            assert hits==(3 if n==545 else 2)
            candidates.append((n,name))
    for label,period in [('full','full'),('2019','T2019')]:
        found=re.search(r'^'+label+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)\s*\n\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)',text,re.M)
        assert found
        values=[];names=[]
        for h in (1,5,22):
            n,name=min(candidates,key=lambda x:score[x[0]].loc[(period,h,x[1]),'m17'])
            values.append(russian(score[n].loc[(period,h,name),'m17']));names.append(name)
        assert list(found.groups())==values+names
    # All nine early primary conditions fail on their existing matched tables.
    for n in (543,544,545):
        early=pd.read_csv(ROOT/f'early_{n}/validation.csv')
        for k in (5,22,63):
            for h in (1,5,22):
                passes=True
                for branch,year in [('full','2016'),('T2019','2018')]:
                    q=early[early.h.eq(h)&early.k.eq(k)&early.branch.eq(branch)]
                    annual=q[q.block.eq(year)].iloc[0];inner=q[q.block.str.contains('Q')]
                    annual_ok=annual.model<annual.control and annual.model<annual.diagonal
                    quarters_ok=int((inner.model.lt(inner.control)&inner.model.lt(inner.diagonal)).sum())>len(inner)/2
                    passes &= annual_ok and quarters_ok
                assert not passes,(n,h,k,'primary early criterion unexpectedly passed')
    decomposition=pd.read_csv(ROOT/'early_543/decomposition.csv').set_index(['branch','h','rule']).sort_index()
    diagnostics=pd.read_csv(ROOT/'early_543/diagnostics.csv')
    for branch,expected in [('full',{'LSRG'}),('T2019',{'LSRG','OGKB','PHOR'})]:
        q=decomposition.loc[(branch,22)]
        assert q.loc['P22','personal']<q.loc['I','personal'] and q.loc['P22','market']>q.loc['I','market']
        q=diagnostics[diagnostics.branch.eq(branch)&diagnostics.h.eq(22)&diagnostics.k.eq(63)]
        assert set(q.loc[q.episodes.ge(22),'ticker'])==expected
    calls=pd.read_csv(ROOT/'precision_543/calls.csv').iloc[0]
    assert calls.calls==10185 and calls.extra_branch==0 and calls.different==0
    independent_calls=[pd.read_csv(ROOT/f'proverka/{p}') for p in ('RESPONSE_CALLS_EARLY_543.csv','RESPONSE_CALLS_543.csv')]
    assert [len(q) for q in independent_calls]==[1890,8085]
    assert all(not q.legacy_branch.any() and not q.changed.any() for q in independent_calls)
    assert sum(map(len,independent_calls))+210==calls.calls
    transfer=pd.read_csv(ROOT/'early_544/transfer.csv')
    for branch,expected in [('full',1),('T2019',4)]:
        q=transfer[transfer.branch.eq(branch)&transfer.h.eq(22)&transfer.k.eq(63)].iloc[0]
        assert q.better==expected
        diagnostic544=pd.read_csv(ROOT/'early_544/diagnostics.csv')
        active=diagnostic544[diagnostic544.branch.eq(branch)&diagnostic544.h.eq(22)&diagnostic544.k.eq(63)]
        assert active.changed.gt(0).sum()==4
    gain=score[543].loc[('T2019',22,'H543_P63'),'m17']-score[544].loc[('T2019',22,'H544_P22'),'m17']
    assert russian(gain)=='0,000002' and russian(gain) in text
    groups=pd.read_csv(ROOT/'deep_544/DELTA_GROUPS.csv')
    q=groups[groups.period.eq('T2019')&groups.h.eq(22)&groups.rule.eq('H544_P22')&groups.axis.eq('ticker')]
    assert len(q)==17 and set(q.loc[q.dq.lt(0),'key'])=={'PHOR'}
    diagnostic545=pd.read_csv(ROOT/'early_545/diagnostics.csv')
    for branch,total in [('full',3910),('T2019',3944)]:
        for k in (5,22,63):
            q=diagnostic545[diagnostic545.branch.eq(branch)&diagnostic545.h.eq(22)&diagnostic545.k.eq(k)]
            assert q.changed.sum()==total
        d=pd.read_csv(ROOT/'early_545/decomposition.csv').set_index(['branch','h','rule']).sort_index()
        assert d.loc[(branch,22,'I'),'total']>decomposition.loc[(branch,22,'I'),'total']
    gain=score[544].loc[('full',22,'H544_P22'),'m17']-score[545].loc[('full',22,'H545_P22'),'m17']
    assert russian(gain)=='0,003792' and russian(gain) in text
    groups=pd.read_csv(ROOT/'deep_545/DELTA_GROUPS.csv')
    q=groups[groups.period.eq('full')&groups.h.eq(22)&groups.rule.eq('H545_P22')&groups.axis.eq('year')]
    contribution=q.loc[q.key.astype(str).eq('2022'),'dq'].item()
    assert russian(-contribution)=='0,004584' and russian(-contribution) in text
    assert q.loc[q.key.astype(str).ne('2022'),'dq'].sum()>0
    for p,sign,token in [('full',-1,'0,011295'),('full_bez2022',-1,'0,000470'),('T2019',1,'0,020496')]:
        diff=score[545].loc[(p,22,'H545_P63'),'m17']-base.loc[(p,22,baseline),'m17']
        assert np.sign(diff)==sign and russian(abs(diff))==token and token in text
    joint=pd.read_csv(ROOT/'deep_545/JOINT.csv')
    q=joint[joint.period.eq('T2019')&joint.h.eq(22)&joint.k.eq(5)].iloc[0]
    assert russian(base.loc[('T2019',22,baseline),'m17']-q.oracle)=='0,365401'
    assert russian(q.c12)=='0,998974' and q.c13>.98 and q.c23>.98
    assert '0,365401' in text and '0,998974' in text and 'без вывода о пределе иных смесей' in text
    scenario=.2*(1.1-1-math.log(1.1))-.1*(1/1.1-1+math.log(1.1))
    assert russian(scenario)=='0,000498' and russian(scenario) in text
    assert '1053' in (ROOT/'g006/reserve/R9.md').read_text()
    assert 'Она ещё не рассчитана' in text and 'не даёт прогнозных признаков' in text
    print('PASS 543 common/personal decomposition,1/3 names and10185=1890+8085+210 calls;544 own better1/4,rounded gain2e-6 fromPHOR;545 complete coverage,2022 contribution,baseline deltas,JOINT,scenario')
    attempts=published_rows('POPYTKI.csv');opens=published_rows('OTKRYTIYA.csv')
    assert [int(r['nomer']) for r in attempts]==list(range(1,len(attempts)+1))
    assert [int(r['nomer']) for r in opens]==list(range(1,len(opens)+1))
    count={p:(len({r['pravilo'] for r in opens if r['period']==p}),sum(r['period']==p for r in opens)) for p in ('full','T2019')}
    assert (len(attempts),count)==(22527,{'full':(1964,5912),'T2019':(1903,5730)})
    assert [int(opens[-1][c]) for c in ('nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019')]==[1964,1903,5912,5730]
    reserve=[];additional=[]
    for n in range(1,8):
        path=ROOT/f'g006/reserve/r{n}'/('out/registry.csv' if n==7 else 'registry.csv')
        with path.open() as f:raw=list(csv.DictReader(f))
        new=raw if n in (1,2) else ([r for r in raw if r['kind']=='new'] if n<7 else [r for r in raw if r['attempt']=='1'])
        reserve.append(len(new))
        additional.extend((f'R{n}_'+r.get('id',r.get('rule','')),r['period'],r['h']) for r in new if r['period'] in ('full','T2019'))
    assert reserve==[3,9,8,6,40,6,88] and sum(reserve)==160
    assert len(additional)==3 and all(p=='T2019' for _,p,_ in additional) and len({name for name,_,_ in additional})==3
    r539=pd.read_csv(ROOT/'early_539/registry.csv');r540=pd.read_csv(ROOT/'early_540/registry.csv')
    assert len(r539)==18 and r539.attempt.sum()==18 and r540.attempt.sum()==12
    assert r539.full.eq(0).all() and r539.test2019.eq(0).all() and r540.full.eq(0).all() and r540.test2019.eq(0).all()
    placebo=pd.read_csv(ROOT/'early_541/placebo.csv')
    assert len(placebo[placebo.variant.ne('D')])==24
    transfer=pd.read_csv(ROOT/'early_544/transfer.csv')
    assert len(transfer)==18 and not transfer.duplicated(['branch','h','k']).any()
    earlycount=int(r539.attempt.sum()+r540.attempt.sum()+len(placebo[placebo.variant.ne('D')])+len(transfer))
    assert earlycount==72 and len(attempts)+sum(reserve)+earlycount==22759
    for token in ('22527','1964/1903','5912/5730','22759','1964/1906','5912/5733','72 ранними'):
        assert token in text,token
    print('PASS primary22527,pairs1964/1903,numbers5912/5730; reserve160 and early72=18+12+24+18 =>22759,pairs1964/1906,numbers5912/5733')
    # All nine expanded report tables, against their saved source tables.
    matches=re.findall(r'^### (H(543|544|545)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',report,re.M|re.S)
    assert len(matches)==9;cells=0
    for name,n_string,section in matches:
        n=int(n_string);s=score[n];b=pd.read_csv(ROOT/f'krug_{n}/DM_BENCHMARKS.csv');b=b[b.pravilo.eq(name)&b.benchmark.eq('harj')].set_index(['period','h']);d=pd.read_csv(ROOT/f'krug_{n}/ZNACH.csv').set_index(['period','h','pravilo'])
        facts=re.findall(r'^(2017–25|2019|03\.02)\s+(1|5|22)\s+([0-9.]+)\s+([0-9.]+)\s+([+−-][0-9.]+)\s+(да|нет)\s*$',section,re.M)
        assert len(facts)==9
        for period,h,target,value,delta,hit in facts:
            p={'2017–25':'full','2019':'T2019','03.02':'extended'}[period];h=int(h);v=s.loc[(p,h,name),'m17'];g=GOALS[p][h]
            assert float(target)==g and value==f'{v:.6f}' and delta.replace('−','-')==f'{v-g:+.6f}' and hit==('да' if v<=g else 'нет')
        ps=re.findall(r'^\s*(1|5|22)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s*$',section,re.M)
        assert len(ps)==3
        for h,*tokens in ps:
            h=int(h);full=b.loc[('full',h)]
            expected=[full.p2,full.p2_holm3_harj,full.p2_holm9,b.loc[('full_bez2022',h),'p2'],d.loc[('extended',h,name),'p2']]
            assert tokens==[f'{x:.4g}' for x in expected];cells+=5
        six=[(p,h) for p in ('full','T2019') for h in (1,5,22)]
        better=sum(s.loc[(p,h,name),'m17']<BEST[p][h] for p,h in six)
        hit=sum(s.loc[(p,h,name),'m17']<=GOALS[p][h] for p,h in six)
        stages=[better==6,all(s.loc[('full',h,name),'m17']<=bound for h,bound in ((1,.3),(5,.6),(22,.7))),all(b.loc[('full',h),'p2']<.01 for h in (1,5,22)),hit==6]
        expected=re.escape(name)+r'\s+'+str(better)+r'/6\s+'+str(hit)+r'/6\s+'+r'\s+'.join('\\+' if v else '−' for v in stages)
        assert re.search(expected,report),name
    assert cells==135
    print('PASS expandedreport81fact/goal/delta/status rows,135p-Holm cells,9stage rows; all543–545numeric references bound to existing tables; no new forecasts')
    for n in (543,544,545):
        verdict=ROOT/f'proverka/VERDIKT_{n}.md'
        assert verdict.exists() and verdict.read_text().strip(),str(verdict)
        for path in (ROOT/f'proverka/CHECK_DEEP_{n}.txt',ROOT/f'proverka/CHECK_D0_{n}.txt'):
            assert path.exists() and 'PASS' in path.read_text(),str(path)
        assert f'{n} CHANNELS PASS' in (ROOT/f'proverka/CHECK_{n}.txt').read_text()
    assert 'Независимая сверка всех трёх кругов завершена.' in text
    assert 'не позволяют считать номинальный p подтверждающим.' in text
    print('PASS status references and warnings against post-selection inference')


if __name__=='__main__':main()
