"""Bind published 540–542 prose/tables to existing aggregates; no forecast readers."""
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


def published_rows(filename,max_round=542):
    # Read ledger identifiers/counters only; no unrelated stored model scores.
    with (ROOT/filename).open() as f:
        return [{k:v for k,v in row.items() if k!='m17'} for row in csv.DictReader(f) if int(row['krug'])<=max_round]


def main():
    text=(ROOT/'SVODKA_540_542.md').read_text();report=(ROOT/'OTCHET_krugi_540_542.md').read_text()
    assert text.strip() in report
    score={n:load_score(n) for n in (152,540,541,542)}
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
    for n in (540,541,542):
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
    for n in (540,541,542):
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
    v540=pd.read_csv(ROOT/'early_540/validation.csv')
    previous=pd.read_csv(ROOT/'early_539/validation.csv')
    support=pd.read_csv(ROOT/'early_540/support.csv')
    for branch,year,total in [('full','2016',4),('T2019','2018',12)]:
        a=v540[v540.branch.eq(branch)&v540.h.eq(5)&v540.k.eq(22)]
        q=a[a.block.eq(year)].iloc[0]
        b=support[support.branch.eq(branch)&support.h.eq(5)&support.k.eq(22)].iloc[0]
        assert b.brier>b.brier_s and q.model<b.loss_s
        old=previous[previous.branch.eq(branch)&previous.h.eq(5)&previous.k.eq(22)].set_index('block')
        assert q.model<old.loc[year,'model']
        quarters=a[a.block.str.contains('Q')].set_index('block')
        wins=quarters.model.lt(quarters.control)&quarters.model.lt(quarters.diagonal)&quarters.model.lt(old.loc[quarters.index,'model'])
        names=set(quarters.index[wins])
        expected={'2015Q3'} if branch=='full' else {'2015Q3','2017Q1'}
        assert len(quarters)==total and names==expected
    support=pd.read_csv(ROOT/'early_541/support.csv')
    q=support[support.branch.eq('T2019')]
    assert q.events.sum()==19 and q.loc[q.ticker.eq('LSRG'),'events'].item()==17
    signs=pd.read_csv(ROOT/'precision_541/signs.csv')
    independent=pd.read_csv(ROOT/'proverka/PRECISION_SIGNS_541.csv')
    keys=['branch','h','k','variant','ticker']
    a=signs.set_index(keys).sort_index();b=independent.set_index(keys).sort_index()
    assert len(a)==714 and len(b)==714
    np.testing.assert_array_equal(a.index,b.index)
    np.testing.assert_array_equal(a.win,b.win)
    assert (a.delta-b.delta).abs().max()<=1e-18
    groups=signs.groupby(['branch','h','k','variant'])[['win','old_win']].sum()
    assert len(groups)==42 and signs.win.ne(signs.old_win).sum()==43 and groups.win.ne(groups.old_win).sum()==18
    phor=a.loc[('full',slice(None),22,'negative','PHOR'),:]
    assert phor.loc[('full',1,22,'negative','PHOR'),'delta']<0 and phor.loc[('full',5,22,'negative','PHOR'),'delta']<0
    assert 'Первично разошлись два счётчика числа имён из-за PHOR.' in text
    assert 'По К544А все 714 знаков до округления совпали.' in text
    assert 'Прежние таблицы сохранены. Вывод не изменился.' in text
    assert groups.loc[(slice(None),slice(None),22,slice(None)),'win'].max()==5
    support=pd.read_csv(ROOT/'early_542/support.csv')
    assert support.loc[support.branch.eq('T2019'),'peer'].sum()==3834
    v542=pd.read_csv(ROOT/'early_542/validation.csv')
    q=v542[v542.branch.eq('T2019')&v542.block.eq('2018')]
    assert len(q)==9 and not (q.model.lt(q.control)&q.model.lt(q.diagonal)).any()
    for p,sign,token in [('full',-1,'0,007291'),('full_bez2022',-1,'0,001700'),('T2019',1,'0,017866')]:
        d=score[542].loc[(p,22,'H542_P63'),'m17']-base.loc[(p,22,baseline),'m17']
        assert np.sign(d)==sign and russian(abs(d))==token and token in text
    joint=pd.read_csv(ROOT/'deep_542/JOINT.csv')
    q=joint[joint.period.eq('T2019')&joint.h.eq(22)&joint.k.eq(5)].iloc[0]
    assert russian(base.loc[('T2019',22,baseline),'m17']-q.oracle)=='0,364750'
    assert russian(q.c23)=='0,999821' and '0,999821' in text and '0,364750' in text
    assert 'дискретного выбора четырёх рядов' in text
    scenario=.1*(1.1-1-math.log(1.1))-.05*(1/1.1-1+math.log(1.1))
    assert russian(scenario)=='0,000249' and russian(scenario) in text
    cover=pd.read_csv(ROOT/'g006/sources/s08/cover_results.csv')
    assert len(cover)==72 and cover.title.isin(['standard','summer','winter']).sum()==71
    assert 'Допуска S08 к моделям по-прежнему нет.' in (ROOT/'g006/sources/s08/cover_result.md').read_text()
    print('PASS 540 annual Brier/QLIKE and shared quarterly wins; 541 events19/LSRG17,714 signs,43record/18group changes; 542 peer3834/deltas/JOINT; EIA71/72,scenario')
    attempts=published_rows('POPYTKI.csv');opens=published_rows('OTKRYTIYA.csv')
    assert [int(r['nomer']) for r in attempts]==list(range(1,len(attempts)+1))
    assert [int(r['nomer']) for r in opens]==list(range(1,len(opens)+1))
    count={p:(len({r['pravilo'] for r in opens if r['period']==p}),sum(r['period']==p for r in opens)) for p in ('full','T2019')}
    assert (len(attempts),count)==(22419,{'full':(1955,5885),'T2019':(1894,5703)})
    assert [int(opens[-1][c]) for c in ('nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019')]==[1955,1894,5885,5703]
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
    earlycount=int(r539.attempt.sum()+r540.attempt.sum()+len(placebo[placebo.variant.ne('D')]))
    assert earlycount==54 and len(attempts)+sum(reserve)+earlycount==22633
    for token in ('22419','1955/1894','5885/5703','22633','1955/1897','5885/5706','54 ранними'):
        assert token in text,token
    print('PASS primary22419,pairs1955/1894,numbers5885/5703; reserve160 and early54=18+12+24 =>22633,pairs1955/1897,numbers5885/5706')
    for n in (540,541,542):
        assert (ROOT/f'proverka/VERDIKT_{n}.md').read_text().strip()
        for path in (ROOT/f'proverka/CHECK_DEEP_{n}.txt',ROOT/f'proverka/CHECK_D0_{n}.txt'):
            assert path.exists() and 'PASS' in path.read_text(),str(path)
        for folder in (f'deep_{n}',f'g006/significance/r{n}'):
            assert (ROOT/folder).is_dir()
    assert 'Поправка Холма не учитывает накопленный отбор.' in text
    print('PASS wording separates initial PHOR discrepancy from complete precision reconciliation; independent status references preserved')
    # All nine expanded report tables, against their saved source tables.
    matches=re.findall(r'^### (H(540|541|542)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',report,re.M|re.S)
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
    print('PASS expandedreport81fact/goal/delta/status rows,135p-Holm cells,9stage rows; all540–542numeric references bound to existing tables; no new forecasts')


if __name__=='__main__':main()
