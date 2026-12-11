"""Known-input full own CLI fixture; explicit toy injection, never real loader."""
import copy
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def configure(tmp,monkeypatch):
    import c106_independent as O
    import c106_independent_book as M
    import c104_independent_book as B
    import c104_reproduce as common
    import c106_reproduce as author
    from c106_provenance import source_closure
    from c106_independent_fixture import payloads,nominal_source
    suite=next(m for name,m in sys.modules.items() if name.endswith('test_c106_research'))
    first=suite.ihs_raw();second=suite.raw([105.]*6+[107.,105.,107.,105.,107.,107.],when='2020-01-06 11:00')
    raw=pd.concat([first,second],ignore_index=True);normal_prepare=M.prepare
    def known(data,ticker='T'):
        c=normal_prepare(data,ticker)
        for day in c['days'].index:
            for k,v in dict(P=105.,S1=99.,R1=110.,atr20=2.,vol20=20.,gamma=1.).items():c['days'].loc[day,k]=v
        c['gamma']=np.ones(len(data));return c
    prepared,metric,record=payloads(tmp,monkeypatch,nominal_source())
    full=copy.deepcopy(prepared['normal']['market']);original=copy.deepcopy(prepared['original']['market'])
    for label,market in [('normal',full),('original',original)]:
        rate=prepared[label]['tables']['rate'];market['stavka']=pd.Series(rate.rate.to_numpy(),index=pd.DatetimeIndex(rate.date))
    full['bary']={f'T{i:02}':known(raw,f'T{i:02}')['bars'].assign(div=0.,zapret_div=False) for i in range(17)}
    full['bumagi']=list(full['bary']);standard=copy.deepcopy(full)
    original['bary']=copy.deepcopy(full['bary']);original['bumagi']=full['bumagi'][:]
    markets=(full,standard,original,dict(synthetic_known_inputs=True))
    monkeypatch.setattr(O,'load_and_validate',lambda:markets)
    monkeypatch.setattr(M,'prepare',known)
    monkeypatch.setattr(common,'operations',lambda:{'S5':{},'S6':{}})
    def provenance(*_):
        paths=source_closure([Path(O.__file__)])
        return dict(synthetic_known_inputs=True,code={str(p):B.sha(p) for p in paths}),paths
    monkeypatch.setattr(O,'input_provenance',provenance)
    bindings={str(p.relative_to(O.ROOT)):B.sha(p) for p in source_closure([Path(O.__file__)])}
    monkeypatch.setattr(author,'proof_guard',lambda *_:dict(parent_go='TOY_ONLY',synthetic=dict(code_sha256=bindings)))
    real_start=O.start
    monkeypatch.setattr(O,'start',lambda *args,**kwargs:real_start(*args,registry=tmp/'registry',**kwargs))
    def zero_controls(full_,standard_,original_,op,strategy,out):
        out.mkdir(exist_ok=False);positions={t:np.zeros(len(b)) for t,b in full_['bary'].items()}
        views={v:B.money_view(full_,positions,out/v,strategy) for v in
            ('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')}
        return dict(views=views)
    monkeypatch.setattr(M,'controls',zero_controls)
    return O,M


def invoke(tmp,monkeypatch,fail=False):
    O,M=configure(tmp,monkeypatch);out=tmp/'own_run'
    if fail:
        original=M.centre
        def partial(market,name,path,cache):
            if name=='S5-2':raise ValueError('known after prior success')
            return original(market,name,path,cache)
        monkeypatch.setattr(M,'centre',partial)
    monkeypatch.setattr(sys,'argv',['c106_independent.py','--out',str(out),'--parent-go','C106_ROOT_GO','--synthetic-proof',str(tmp/'toy-proof')])
    if fail:
        try:O.main()
        except ValueError as e:assert str(e)=='known after prior success'
        else:raise AssertionError('Expected failed callback')
    else:O.main()
    return out
