"""Pure C104 synthetic fixtures, no real data or historical execution."""
import importlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def bars(closes,when='2020-01-02 11:00',volume=1.):
    c=np.asarray(closes,float);v=np.broadcast_to(volume,c.shape).astype(float).copy()
    return pd.DataFrame({'vremya':pd.date_range(when,periods=len(c),freq='10min'),
        'open':c.copy(),'high':c.copy(),'low':c.copy(),'close':c,'volume':v})



def context(b,A=2.,Q=20.):
    ctx=importlib.import_module('c104_patterns').prepare(b);day=b.vremya.iloc[0].normalize()
    for key,value in dict(P=10.,S1=8.,R1=10.,R2=12.,atr20=A,vol20=Q).items():ctx['days'].loc[day,key]=value
    return ctx



def synthetic_view():
    frame=pd.DataFrame({'value':[1.]})
    return {'views':{'primary':{'tables':{k:frame.copy() for k in ['positions','events','trades','ledger','dni']},'metadata':{}}}}



def monetary_payload(monkeypatch,zero=False):
    import types
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'scripts/diap'))
    B=importlib.import_module('c104_book');I=importlib.import_module('c_ispolnenie')
    b=bars([100.,110.,121.,121.]);b.open=[100.,100.,110.,121.];b['div']=[0.,0.,.01,0.];b['den']=b.vremya.dt.normalize()
    if zero:
        dates=pd.to_datetime([f'{y}-01-0{d} 11:00' for y in range(2015,2022) for d in [2,3]])
        b=pd.DataFrame(dict(vremya=dates,den=dates.normalize(),open=100.,high=100.,low=100.,close=100.,volume=1.,div=0.))
    p=np.zeros(len(b)) if zero else np.array([0.,1.,1.,0.])
    rate=pd.Series(.1,index=pd.DatetimeIndex(b.den.unique()))
    market={'bary':{'T':b},'bumagi':['T'],'stavka':rate}
    monkeypatch.setattr(B,'finance',lambda:(types.SimpleNamespace(_plecho=lambda *args:None),I))
    tables=B.assemble(market,{'T':p});result={'views':{'primary':{'tables':tables,'market':market}}}
    metrics=B.score_result(result,'S5')['primary'];target={'S5':dict(sharpe_ew=1.28,dohodnost_pct=1.8,prosadka_pct=-1.9,dolya_pribylnyh_dnej_pct=57.8)}
    return tables,metrics,target



def production_fixture(tmp_path,monkeypatch,bad_name=None,bad_view=None,bad_kind=None):
    """Fixed8/14 pure monetary fixture; not a historical/strategy RUN."""
    import copy
    from c104_artifacts import RunStore
    from c104_provenance import target_snapshot
    t,m,_=monetary_payload(monkeypatch,zero=True)
    t['events']=pd.DataFrame(columns=['signal_bar']);t['ledger']=pd.DataFrame(columns=['bar','delta_x'])
    targets={'S5':dict(sharpe_ew=1.28,dohodnost_pct=1.8,prosadka_pct=-1.9,dolya_pribylnyh_dnej_pct=57.8),
             'S6':dict(sharpe_ew=2.06,dohodnost_pct=3.7,prosadka_pct=-4.7,dolya_pribylnyh_dnej_pct=61.4)}
    path=tmp_path/'targets.csv';path.write_text('strategiya,pokazatel,znachenie\n'+''.join(f'{s},{k},{v}\n' for s,values in targets.items() for k,v in values.items()))
    out=tmp_path/'run';store=RunStore(out,{'target_csv':target_snapshot(path)})
    names=[f'{s}-{n}' for s in ['S5','S6'] for n in [1,2,3]];result=dict(names=names,centres={},controls={})
    fixed=('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')
    for name in ['control_S5','control_S6']+names:
        strategy=name[-2:] if name.startswith('control') else name[:2];views=fixed if name.startswith('control') else ('primary',)
        metric=copy.deepcopy(m);gap={}
        for k,goal in targets[strategy].items():gap[k]=max(0.,(abs(metric[k])-abs(goal))/abs(goal) if k=='prosadka_pct' else (goal-metric[k])/abs(goal))
        metric['deviations']=gap;metric['mera']=max(gap.values())
        scores={v:copy.deepcopy(metric) for v in views}
        if name==bad_name:
            if bad_kind=='empty':scores[bad_view]={}
            elif bad_kind=='partial':del scores[bad_view]['sharpe_ew']
        payload={'views':{v:{'tables':copy.deepcopy(t),'metadata':{'synthetic':True}} for v in views}}
        manifest=store.evaluate(name,strategy,lambda p=payload:p,scorer=lambda _,s=scores:s)
        if name.startswith('control'):result['controls'][strategy]=manifest
        else:result['centres'][name]=dict(attempt_id=manifest['attempt_id'],metrics=manifest['views']['primary']['metrics'],primary_screen={})
    store.finish(result);path.unlink()
    return out
