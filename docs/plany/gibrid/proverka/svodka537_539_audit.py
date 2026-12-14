"""Bind published 537–539 prose/tables to existing aggregates; no forecast readers."""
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


def published_rows(filename,max_round=539):
    # Read ledger identifiers/counters only; no unrelated stored model scores.
    with (ROOT/filename).open() as f:
        return [{k:v for k,v in row.items() if k!='m17'} for row in csv.DictReader(f) if int(row['krug'])<=max_round]


def main():
    text=(ROOT/'SVODKA_537_539.md').read_text();report=(ROOT/'OTCHET_krugi_537_539.md').read_text()
    assert text.strip() in report
    score={n:load_score(n) for n in (152,537,538,539)}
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
    for n in (537,538,539):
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
    for n in (537,538,539):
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
    support=pd.read_csv(ROOT/'early_537/support.csv')
    assert support.observed.lt(support.expected).all()
    for branch,year in [('full','2016'),('T2019','2018')]:
        q=pd.read_csv(ROOT/'early_537/validation.csv')
        q=q[q.branch.eq(branch)&q.block.eq(year)&q.h.eq(22)]
        assert len(q)==3 and q.model.gt(q.control).all() and q.model.gt(q.diagonal).all()
        q=pd.read_csv(ROOT/'early_538/validation.csv')
        q=q[q.branch.eq(branch)&q.block.eq(year)&q.h.eq(1)&q.k.eq(22)].iloc[0]
        assert q.model<q.control and q.model>q.diagonal
    delta=score[538].loc[('T2019',1,'H538_P5'),'m17']-base.loc[('T2019',1,baseline),'m17']
    assert russian(-delta)=='0,000626' and russian(-delta) in text
    assert score[538].loc[('full',1,'H538_P5'),'m17']>base.loc[('full',1,baseline),'m17']
    transitions=pd.read_csv(ROOT/'early_539/transitions.csv')
    q=transitions[transitions.branch.eq('T2019')&transitions.h.eq(22)&transitions.k.eq(22)].iloc[0]
    assert [russian(q.brier),russian(q.brier_dir)]==['0,211705','0,205225']
    assert russian(q.brier) in text and russian(q.brier_dir) in text
    for p,sign,token in [('full',-1,'0,009883'),('full_bez2022',1,'0,001422'),('T2019',1,'0,014550')]:
        d=score[539].loc[(p,22,'H539_P63'),'m17']-base.loc[(p,22,baseline),'m17']
        assert np.sign(d)==sign and russian(abs(d))==token and token in text
    joint=pd.read_csv(ROOT/'deep_539/JOINT.csv')
    q=joint[joint.period.eq('T2019')&joint.h.eq(22)&joint.k.eq(5)].iloc[0]
    assert russian(base.loc[('T2019',22,baseline),'m17']-q.oracle)=='0,362639'
    assert '0,362639' in text and 'дискретных' in text and 'На смеси вывод не переносится' in text
    correlations=q[['c12','c13','c23']].astype(float)
    interval=russian(correlations.min(),3)+'–'+russian(correlations.max(),3)
    assert interval=='0,860–0,978' and interval in text
    scenario=.2*(1.05-1-math.log(1.05))-.1*(1/1.05-1+math.log(1.05))
    assert russian(scenario)== '0,000125' and russian(scenario) in text
    print('PASS 537 observed<expected, h22 annual controls; 538 h1 controls and T2019 gain; 539 Brier/deltas/discrete bound/correlations/scenario')
    # Restrict counters to the registered end of round 539, even after later work.
    attempts=published_rows('POPYTKI.csv');opens=published_rows('OTKRYTIYA.csv')
    assert [int(r['nomer']) for r in attempts]==list(range(1,len(attempts)+1))
    assert [int(r['nomer']) for r in opens]==list(range(1,len(opens)+1))
    count={p:(len({r['pravilo'] for r in opens if r['period']==p}),sum(r['period']==p for r in opens)) for p in ('full','T2019')}
    assert (len(attempts),count)==(22311,{'full':(1946,5858),'T2019':(1885,5676)})
    assert [int(opens[-1][c]) for c in ('nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019')]==[1946,1885,5858,5676]
    reserve=[];additional=[]
    for n in range(1,8):
        path=ROOT/f'g006/reserve/r{n}'/('out/registry.csv' if n==7 else 'registry.csv')
        with path.open() as f:raw=list(csv.DictReader(f))
        new=raw if n in (1,2) else ([r for r in raw if r['kind']=='new'] if n<7 else [r for r in raw if r['attempt']=='1'])
        reserve.append(len(new))
        additional.extend((f'R{n}_'+r.get('id',r.get('rule','')),r['period'],r['h']) for r in new if r['period'] in ('full','T2019'))
    assert reserve==[3,9,8,6,40,6,88] and sum(reserve)==160
    assert len(additional)==3 and all(p=='T2019' for _,p,_ in additional) and len({name for name,_,_ in additional})==3
    reg=pd.read_csv(ROOT/'early_539/registry.csv')
    assert len(reg)==18 and reg.attempt.eq(1).all() and reg.full.eq(0).all() and reg.test2019.eq(0).all()
    assert set(reg.period)=={'val2016','val2018'}
    merged=reg.merge(transitions[['branch','h','k','loss_dir']],on=['branch','h','k'],validate='one_to_one',suffixes=('_r','_t'))
    np.testing.assert_array_equal(merged.loss_dir_r,merged.loss_dir_t)
    assert len(attempts)+sum(reserve)+reg.attempt.sum()==22489
    for token in ('22311','1946/1885','5858/5676','22489','1946/1888','5858/5679','18 ранними'):
        assert token in text,token
    print('PASS ledger22311,pairs1946/1885,numbers5858/5676; reserve160 and earlycontrols18 =>22489,pairs1946/1888,numbers5858/5679')
    # Interpretation/status are tied to already completed independent checks.
    source=(ROOT/'g006/sources/s08/README.md').read_text()
    assert '**Источник в модель не допущен.**' in source and 'публичной версии' in source
    assert 'проблема SBER не установлена для S02' in (ROOT/'kartochki/K541_krug538.md').read_text()
    assert 'Совпадение источников не' in text and 'доказано. Строки не исключали.' in text
    for n in (537,538,539):
        assert (ROOT/f'proverka/VERDIKT_{n}.md').read_text().strip()
        assert f'{n} CHANNELS PASS' in (ROOT/f'proverka/CHECK_{n}.txt').read_text()
        for path in (ROOT/f'proverka/CHECK_DEEP_{n}.txt',ROOT/f'proverka/CHECK_D0_{n}.txt'):
            assert path.exists() and 'PASS' in path.read_text(),str(path)
        for folder in (f'deep_{n}',f'g006/significance/r{n}'):
            assert (ROOT/folder).is_dir()
    assert 'Все три круга численно сверены независимым кодом.' in text
    assert 'Холм не учитывает историю исследовательского отбора.' in text
    print('PASS no acceptance claim, sources08 inadmissible/status logs, registered comparison interpretation; no new forecasts or loss partitions')
    # All nine expanded report tables, against their saved source tables.
    matches=re.findall(r'^### (H(537|538|539)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',report,re.M|re.S)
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
    print('PASS expandedreport81fact/goal/delta/status rows,135p-Holm cells,9stage rows; all537–539numeric references bound to existing tables; no new forecasts')


if __name__=='__main__':main()
