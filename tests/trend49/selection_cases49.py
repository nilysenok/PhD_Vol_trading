"""Inherited tie/reserve/NONE and real saved-curve U6 over all129 opened entries."""
import numpy as np
import pandas as pd
import pytest
from .fixtures_runtime49 import physical8,selection_schema,wide49


def eligible_frame(api,status):
    frame=selection_schema(api,status)
    # Synthetic admission wire deliberately satisfies the published existing criteria.
    for key in ('sharpe','sharpe_h1','sharpe_h2','sharpe_next'):frame[key]=1.
    frame['ret_calendar']=15.;frame['wr_orig']=60.;frame['eligible']=True
    frame['orig_goals_met']=True;frame['admitted']=True;frame['reason']=''
    frame['K_orig_k']=0.;frame['mera_orig_k']=0.
    return frame


def test_real_selector_tie_then_reserve_and_NONE(api,tmp_path,monkeypatch):
    _,_,_,status=physical8(api,tmp_path/'cel',monkeypatch);frame=eligible_frame(api,status)
    named,none,dropped=api['PICK'].select49(frame)
    first=named['G49A'];assert first in api['G'].family_nodes('G49A')
    frame.loc[frame.name==first,'eligible']=False
    reserve=api['PICK'].select49(frame)[0]['G49A'];assert reserve!=first
    frame.loc[:,'eligible']=False
    assert api['PICK'].select49(frame)[0]=={} and 'G49A' in api['PICK'].select49(frame)[1]


def test_real_U6_history129_not_history127_and_not_abs_correlation(api,tmp_path,monkeypatch):
    _,_,_,status=physical8(api,tmp_path/'cel',monkeypatch);frame=eligible_frame(api,status)
    # Only one eligible point makes exact U6 rejection observable without reserve ambiguity.
    name=api['G'].family_nodes('G49A')[0];frame.loc[:,'eligible']=False;frame.loc[frame.name==name,'eligible']=True
    candidate=wide49(api,20);candidate.P[:,:3]=1.;candidate.G[:,0]=np.linspace(-.01,.02,20)
    reverse=wide49(api,20);reverse.P[:,:3]=1.;reverse.G[:,0]=-candidate.G[:,0]
    duplicate=wide49(api,20);duplicate.P=candidate.P.copy();duplicate.G=candidate.G.copy()
    paths={};candidate_path=tmp_path/'candidate'/'daily.parquet'
    api['R'].save_series(candidate_path,candidate,candidate);paths[name]=candidate_path
    opened=[]
    for i in range(1,130):
        n='SYNTHETIC_OLD_OPEN_'+str(i);opened.append(n);path=tmp_path/str(i)/'daily.parquet'
        w=duplicate if i==129 else reverse
        api['R'].save_series(path,w,w);paths[n]=path
    actual=api['PICK'].DOC14.overlap;calls=[]
    def overlap(a,b):calls.append(b);return actual(a,b)
    monkeypatch.setattr(api['PICK'].DOC14,'overlap',overlap)
    # Negative correlation is not a duplicate despite identical occupied days.
    assert actual(candidate_path,paths[opened[0]])[1]<-.99
    named,none,dropped=api['PICK'].select49(frame,opened=opened,path_of=paths.__getitem__)
    assert named=={} and 'G49A' in none and len(calls)==129
    assert dropped and dropped[0][1]==opened[-1]
