"""Bind published 534–536 prose/tables to existing aggregates; no forecast readers."""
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


def published_rows(filename,max_round=536):
    # Read ledger identifiers/counters only; no unrelated stored model scores.
    with (ROOT/filename).open() as f:
        return [{k:v for k,v in row.items() if k!='m17'} for row in csv.DictReader(f) if int(row['krug'])<=max_round]


def main():
    text=(ROOT/'SVODKA_534_536.md').read_text();report=(ROOT/'OTCHET_krugi_534_536.md').read_text()
    assert text.strip() in report
    score={n:load_score(n) for n in (152,534,535,536)}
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
    for n in (534,535,536):
        for k in (5,22,63):
            name=f'H{n}_P{k}'
            hits=sum(score[n].loc[('full',h,name),'m17']<=GOALS['full'][h] for h in (1,5,22))
            assert hits==2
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
    for n in (534,535,536):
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
    # Calendar changes are taken from the completed independent technical comparison.
    calendar=pd.read_csv(ROOT/'proverka/CALENDAR_534.csv')
    assert calendar.loc[calendar.period.eq('T2019'),'changed'].eq(0).all()
    assert set(calendar.loc[calendar.period.eq('full'),'first'])=={'2022-03-24'}
    assert '24.03.2022' in text and 'не изменился ни один прогноз' in text
    support=pd.read_csv(ROOT/'early_534/support.csv').set_index('year')
    assert support.loc[2016,'available']==0
    support=pd.read_csv(ROOT/'early_535/support.csv').set_index('year')
    assert support.loc[2016,'available']==4119 and support.loc[2016,'rows']==4284
    assert '4119' in text and '4284' in text
    early=pd.read_csv(ROOT/'early_535/validation.csv')
    for branch,year,kind in [('full','2016','gain'),('T2019','2018','loss')]:
        q=early[early.branch.eq(branch)&early.block.eq(year)&early.h.eq(22)&early.k.eq(5)].iloc[0]
        advantage=q.control-q.model
        assert (advantage>0)==(kind=='gain')
        assert russian(abs(advantage)) in text
    events=pd.read_csv(ROOT/'early_536/events.csv');events=events[events.h.eq(22)].set_index(['branch','k'])
    for branch in ('full','T2019'):
        common=events.loc[(branch,5)];allocated=events.loc[(branch,22)];severity=events.loc[(branch,63)]
        assert allocated.brier<common.brier and allocated.brier>allocated.brier0 and common.brier>common.brier0
        assert severity.mae>common.mae
    for period,word in [('full','saving'),('full_bez2022','harm'),('T2019','harm')]:
        diff=score[536].loc[(period,22,'H536_P63'),'m17']-base.loc[(period,22,baseline),'m17']
        assert (diff<0)==(word=='saving') and russian(abs(diff)) in text
    joint=pd.read_csv(ROOT/'deep_536/JOINT.csv');joint=joint[joint.period.eq('T2019')&joint.h.eq(22)]
    assert set(joint.k)=={5,22,63}
    assert russian(joint.oracle.max())=='0,027289' and russian(joint.oracle.max()) in text
    gap=base.loc[('T2019',22,baseline),'m17']-.310
    assert russian(gap)=='0,081451' and russian(gap) in text
    correlations=joint[['c12','c13','c23']].to_numpy()
    interval=russian(np.min(correlations),3)+'–'+russian(np.max(correlations),3)
    assert interval=='0,893–0,999' and interval in text
    scenario=.05*(.2-math.log1p(.2))-.02*(1/1.2-1+math.log1p(.2))
    assert russian(scenario,5)=='0,00057' and '0,00057' in text
    tests=pd.read_csv(ROOT/'g006/reserve/r7/out/tests.csv')
    own=tests[tests.contrast.eq('Xmean_A')&tests.part.isin(['total','within'])]
    assert len(own)==8 and own.passed.all()
    broad=tests[tests.contrast.eq('V_A')&tests.scale.eq('clip')&tests.part.eq('total')]
    assert len(broad)==2 and broad.names.eq(8).all() and not broad.passed.any()
    r7=(ROOT/'g006/checks/r7/VERDIKT.md').read_text()
    assert 'PASS после исправления преждевременного статуса допуска до' in r7
    assert re.search(r'минимум(?:е)?\s+9',text) and '8 имён из 17' in text
    assert 'После ограничения на каждой опоре' in text
    assert 'Все три круга проверены независимым кодом.' in text
    final536=(ROOT/'proverka/CHECK_536.txt').read_text()
    assert '536 12784731 comparisons;' in final536 and '536 CHANNELS PASS;' in final536
    assert '"status": "PASS"' in (ROOT/'proverka/CHECK_DEEP_536.txt').read_text()
    assert 'PASS all D0 bootstrap counts exactly' in (ROOT/'proverka/CHECK_D0_536.txt').read_text()
    print('PASS minima6, allnineearlyconditions,534calendar/support,5354119/4284/controls,536Brier/severity/deltas,JOINT,scenario,R7cliptotal8names')
    # Cumulative counters, at the end of 536 even if later rows are appended.
    attempts=published_rows('POPYTKI.csv');opens=published_rows('OTKRYTIYA.csv')
    assert [int(r['nomer']) for r in attempts]==list(range(1,len(attempts)+1))
    assert [int(r['nomer']) for r in opens]==list(range(1,len(opens)+1))
    count={p:(len({r['pravilo'] for r in opens if r['period']==p}),sum(r['period']==p for r in opens)) for p in ('full','T2019')}
    assert (len(attempts),count)==(22203,{'full':(1937,5831),'T2019':(1876,5649)})
    for r in opens[-1:]:
        assert [int(r[c]) for c in ('nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019')]==[1937,1876,5831,5649]
    reserve_attempts=[];extra=[]
    for n in range(1,8):
        path=ROOT/f'g006/reserve/r{n}'/('out/registry.csv' if n==7 else 'registry.csv')
        with path.open() as f:raw=list(csv.DictReader(f))
        if n in (1,2):new=raw
        elif n<7:new=[r for r in raw if r['kind']=='new']
        else:new=[r for r in raw if r['attempt']=='1']
        reserve_attempts.append(len(new))
        extra.extend((f'R{n}_'+r.get('id',r.get('rule','')),r['period'],r['h']) for r in new if r['period'] in ('full','T2019'))
        if n==7:
            assert len(raw)==88 and len(new)==88
            repeats=[r for r in raw if r['repeat']=='True']
            assert {(r['anchor'],r['scale'],r['rule']) for r in repeats}=={('K14',s,k) for s in ('raw','clip') for k in ('V','I')}
            with (ROOT/'g006/reserve/r6/registry.csv').open() as f:r6=list(csv.DictReader(f))
            for r in repeats:
                target=('raw_' if r['scale']=='raw' else '')+('C' if r['rule']=='V' else 'I')
                prior=[x for x in r6 if x['rule']==target];assert len(prior)==1
                assert abs(Decimal(r['total'])-Decimal(prior[0]['score']))<=Decimal('1e-10')
    assert reserve_attempts==[3,9,8,6,40,6,88] and sum(reserve_attempts)==160
    assert len(extra)==3 and all(p=='T2019' for _,p,_ in extra) and len({name for name,_,_ in extra})==3
    assert len(attempts)+sum(reserve_attempts)==22363
    assert '22363' in text and '1937/1879' in text and '5831/5652' in text
    assert '22203' in text and '1937/1876' in text and '5831/5649' in text
    print('PASS primary22203; pair1937/1876,num5831/5649; reserve160=[3,9,8,6,40,6,88]; combined22363,1937/1879,5831/5652;fourrepeatmarks and storedR6equalities')
    # All nine expanded report tables, including the explicitly invalid archive.
    matches=re.findall(r'^### (H(534|535|536)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',report,re.M|re.S)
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
    print('PASS expandedreport81fact/goal/delta/status rows,135p-Holm cells,9stage rows; all534–536numeric references bound to existing tables; no new forecasts')
    print('PASS updatedR7clipqualification and final536status matched existing independent check logs')


if __name__=='__main__':main()
