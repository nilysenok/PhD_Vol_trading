"""Independent cold synthetic block exercises table schema without model fitting."""
from datetime import date,timedelta
import numpy as np
from .deep_check_blocks import block_tables
from .deep_check_outer import outer_tables,REFS


def run():
    n=6;shape=(n,17);parent=np.ones(shape);s=np.arange(np.datetime64('2001-01-03'),np.datetime64('2001-01-09'))
    vintages=[]
    for value in s:
        d=date.fromisoformat(str(value))-timedelta(days=2)
        vintages.append(str(d-timedelta(days=(d.weekday()-4)%7)))
    a=dict(query_LJ=parent,query_s=s,names=np.array([f'N{i}' for i in range(17)]),active=np.zeros(17,bool),
        eligible=np.zeros(shape,bool),common_only=np.zeros(shape,bool),fallback=np.ones(shape,bool),
        query_source_vintage=np.array(vintages,dtype='datetime64[D]'),query_q=np.full((n,2),np.nan),q0=np.zeros(2),
        uncapped=np.full((4,n,17),np.nan),capped=np.full((4,n,17),np.nan),query_z=np.full((n,17,3),np.nan),
        parameter_source=np.array(['COLD','COLD']),private_ready=np.zeros(shape,bool),train_common=np.zeros(0,bool),
        train_i=np.empty(0,int),train_s=np.empty(0,dtype='datetime64[D]'),train_q=np.empty((0,2)),
        train_source_vintage=np.empty(0,dtype='datetime64[D]'),selected=np.zeros(0,bool),weights=np.empty(0),
        counts=np.zeros(17,int),q_counts=np.zeros(17,int),vintage_counts=np.zeros(17,int),m=np.array(0),D=np.array(0),
        rank=np.array(0),required_rank=np.array(0),rank_pass=np.array(False),fitted=np.zeros(2,bool),reference=np.array(np.nan),
        tolerance=np.array(np.nan),nuisance_singular_values=np.empty(0),augmented_singular_values=np.empty(0),residual_singular_values=np.empty(0))
    y=np.ones(shape);y[0,0]=np.nan;y[1,2]=0.;y[2:4,3]=np.nan
    refs={r:parent.copy() for r in (*REFS,'S')};refs['XP']=parent*1.1
    targets=np.broadcast_to((s+np.timedelta64(1,'D'))[:,None],shape)
    tables={};key=dict(branch='synthetic',block='2001',h=1)
    ok,w=block_tables(a,y,refs,key,tables);outer_tables(a,y,refs,targets,ok,w,key,tables)
    assert len(tables)==14 and len(tables['direction_cost'])==15
    assert len(tables['name_gain'])==15*17
    assert len(tables['profile_totals'])==30 and len(tables['component_gain'])==3
    assert len(tables['target_extremes'])==14*2*5*17
    assert all(r['gain']==0 for r in tables['borrowed_gain'])
    assert all(r['delta_norm']==0 for r in tables['delta_norms'])
    assert all(r['ordinary_delta']==0 for r in tables['direction_cost'] if not r['pair'].endswith('XP'))
    return dict(cold_table_schema=True,zero_beta_not_fake_fit=True,exact_extreme_vectors=True)
