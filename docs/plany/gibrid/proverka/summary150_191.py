"""Independent prescribed-gate counts from published REZ/ZNACH only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

DOC=Path(__file__).resolve().parents[1]
KEYS=[(p,h) for p in ('full','T2019') for h in (1,5,22)]
TARGET=np.array([.292,.469,.678,.207,.293,.310])
BEST=np.array([.359757280,.625507042,.801045774,.267570013,.371057232,.396869753])
BEST_DISPLAY=np.array([.3598,.6255,.8010,.2676,.3711,.3969])
FULL_GATE=np.array([.300,.600,.700])


def classification(facts,pvalues,best=BEST):
    facts=np.asarray(facts,dtype=float);pvalues=np.asarray(pvalues,dtype=float)
    assert facts.shape==(6,) and pvalues.shape==(3,)
    assert np.isfinite(facts).all() and (facts>=0).all()
    assert np.isfinite(pvalues).all() and ((pvalues>=0)&(pvalues<=1)).all()
    goals=facts<=TARGET
    return dict(plan0=bool(np.all(facts<best)),plan1=bool(np.all(facts[:3]<=FULL_GATE)),
        plan2=bool(np.all(pvalues<.01)),plan3=bool(np.all(goals)),
        goals=int(goals.sum()),goals_full=int(goals[:3].sum()),goals_T2019=int(goals[3:].sum()))


def component_references():
    root=DOC.parents[3]
    lg=root/'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady'
    xgb=root/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x026'
    paths=[lg/'LGBM_NH_POTERI_full_h1.parquet',lg/'LGBM_NH_POTERI_full_h5.parquet',
        xgb/'XGB_X026_POTERI_full_h22.parquet',lg/'LGBM_NH_POTERI_T2019_h1.parquet',
        lg/'LGBM_NH_POTERI_T2019_h5.parquet',lg/'LGBM_NH_POTERI_T2019_h22k1.parquet']
    values=[];provenance=[]
    for key,path in zip(KEYS,paths):
        p=pd.read_parquet(path,columns=['ticker','date','loss','v_m17'])
        p=p.loc[p.v_m17&p.loss.notna()]
        assert p.ticker.nunique()==17
        if key[0]=='full':assert p.date.dt.year.between(2017,2025).all()
        else:assert p.date.dt.year.eq(2019).all()
        value=float(p.groupby('ticker').loss.mean().mean());values.append(value)
        provenance.append(dict(period=key[0],h=key[1],path=str(path),m17=value,
            rows=len(p),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    np.testing.assert_allclose(values,BEST,rtol=0,atol=5e-10)
    return np.asarray(values),provenance


def audit():
    rows=[];inputs=[];smallest=np.inf;best,references=component_references()
    for n in range(150,192):
        rez_path=DOC/f'krug_{n}/REZ.csv';dm_path=DOC/f'krug_{n}/ZNACH.csv'
        rez=pd.read_csv(rez_path);dm=pd.read_csv(dm_path)
        for path in (rez_path,dm_path):inputs.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        names=sorted(rez.pravilo.unique());assert len(names)==3
        rez=rez.set_index(['period','h','pravilo']);dm=dm.set_index(['period','h','pravilo'])
        assert not rez.index.duplicated().any() and not dm.index.duplicated().any()
        for name in names:
            facts=np.array([rez.loc[(period,h,name),'m17'] for period,h in KEYS])
            ps=np.array([dm.loc[('full',h,name),'p2'] for h in (1,5,22)])
            row=dict(round=n,rule=name,**classification(facts,ps,best))
            row['plan0_display']=classification(facts,ps,BEST_DISPLAY)['plan0']
            row.update({f'{period}_h{h}':float(v) for (period,h),v in zip(KEYS,facts)})
            row.update({f'p2_full_h{h}':float(v) for h,v in zip((1,5,22),ps)})
            rows.append(row);smallest=min(smallest,float(np.min(abs(facts-best))))
    table=pd.DataFrame(rows)
    assert len(table)==126 and not table.rule.duplicated().any()
    counts={f'plan{i}':int(table[f'plan{i}'].sum()) for i in range(4)}
    exact={str(k):int(table.goals.eq(k).sum()) for k in range(7)}
    at_least={str(k):int(table.goals.ge(k).sum()) for k in range(1,7)}
    three=table.loc[table.goals.eq(3)]
    check=dict(status='PASS',rounds=[150,191],formulas=len(table),gate_counts_independent=counts,
        goal_count_exact=exact,goal_count_at_least=at_least,
        plan0_display_precision_count=int(table.plan0_display.sum()),
        plan0_rounding_changed_cases=table.loc[table.plan0.ne(table.plan0_display),['round','rule','plan0','plan0_display','T2019_h22']].to_dict('records'),
        component_reference_inputs=references,
        all_exact_three_are_full=bool((three.goals_full.eq(3)&three.goals_T2019.eq(0)).all()),
        exact_three_cases=three[['round','rule','goals_full','goals_T2019']].to_dict('records'),
        maximum_goals=int(table.goals.max()),nearest_plan0_margin_to_given_reference=smallest,
        definitions=dict(plan0='strictly first vs independent M17 from six primary daily-loss files; nine-digit BEST cross-check',
            plan1='all full <=0.300/0.600/0.700 independently',
            plan2='raw two-sided DM–NW p2<0.01 on all three full horizons',
            plan3='all six original targets; no preceding gate required',
            goal_counts='exact and at-least counts both reported; target equality accepted'),
        input_hashes=inputs)
    table.to_csv(DOC/'proverka/SUMMARY150_191_INDEPENDENT.csv',index=False)
    (DOC/'proverka/CHECK_SUMMARY150_191.json').write_text(json.dumps(check,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in check.items() if k not in ('input_hashes','definitions','exact_three_cases','component_reference_inputs')},ensure_ascii=False))


if __name__=='__main__':audit()
