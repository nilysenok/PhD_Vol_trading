# coding: utf-8
"""Versioned original-mean17 selection; never replaces historical columns."""
import numpy as np
import pandas as pd
import cel_grid48 as G
import cel_metr as M
import cel_dannye as D
import cel_doc14 as DOC14

VERSION='orig17-calendar-v1'

def orig_share(w,rows):
    per=M.ticker_rows(w,rows,D.TICKERS)
    if set(per.ticker)!=set(D.TICKERS) or len(per)!=17:
        raise ValueError('orig17 requires all17 eligible ticker histories; no fabricated rows')
    return float(per.win_rate.mean())

def _family_complete(names):
    return {f:set(G.family_nodes(f)+[n[:-3] for n in G.family_nodes(f)])<=set(names) for f in G.FAMILY_RU48}

def selection48(df,control_wr,orig_values=None,duplicates=(),outcomes=None):
    if type(control_wr) not in (int,float,np.float64) or not np.isfinite(control_wr):raise ValueError('control wr must be measured exactly')
    df=df.copy();known={p.name for p in G.krug48()}
    if not df.name.is_unique or not set(df.name)<=known:raise ValueError('selection48 names')
    complete=_family_complete(df.name);own={p.name:p.fam.rstrip('0') for p in G.krug48()};mask=np.asarray([complete[own[n]] for n in df.name],bool)
    if len(df)!=24 and (not isinstance(outcomes,dict) or outcomes.get('completed') is not True or outcomes.get('completed_names')!=list(df.name) or outcomes.get('valid_rows')!=len(df)):raise ValueError('selection48 partial requires genuine outcomes')
    if not len(df):df['admitted']=pd.Series(dtype=bool)
    if df['admitted'].dtype.kind!='b':raise ValueError('selection48 admitted must be bool')
    for col in ('sharpe','sharpe_h1','sharpe_h2','sharpe_next','wr_t','mera_k','ret_k','lag_sharpe','lag_dd'):
        df[col]=np.asarray(df[col],float)
        if not np.isfinite(df[col]).all():raise ValueError('selection48 nonfinite '+col)
    kval=np.asarray(df.K_k,float)
    if not np.isfinite(kval[mask]).all() or not np.isnan(kval[~mask]).all():raise ValueError('selection48 K known/incomplete mismatch')
    out=df[['num','name','fam','sharpe','sharpe_h1','sharpe_h2','sharpe_next','admitted','wr_t','mera_k','K_k']].copy()
    out['version']=VERSION;out['control_wr_orig']=control_wr
    out['wr_orig']=np.asarray([orig_values[n] if orig_values is not None else v for n,v in zip(df.name,df.wr)],float)
    if not np.isfinite(out.wr_orig).all():raise ValueError('selection48 nonfinite orig17')
    out['ret_calendar']=df['ret_k'].values;out['lag_sharpe']=df['lag_sharpe'].values
    out['lag_ret_calendar']=np.maximum(0,(14.8-out.ret_calendar)/14.8);out['lag_dd']=df['lag_dd'].values
    out['lag_wr_orig']=np.maximum(0,(52.2-out.wr_orig)/52.2)
    out['mera_orig_k']=out[['lag_sharpe','lag_ret_calendar','lag_dd','lag_wr_orig']].max(axis=1)
    measures=dict(zip(out.name,out.mera_orig_k));out['K_orig_k']=[float(np.mean([measures[n]]+[measures[x] for x in G.neighbours_names(n)])) if complete[own[n]] else float('nan') for n in out.name]
    reasons=[]
    for r in out.itertuples():
        fail=[]
        if not complete[own[r.name]]:fail.append('UNKNOWN/unit-incomplete')
        if not r.admitted:fail.append('admitted/next')
        if min(r.sharpe,r.sharpe_h1,r.sharpe_h2)<.92:fail.append('Sharpe whole/halves')
        if r.ret_calendar<14.8:fail.append('calendar income')
        if r.wr_orig<control_wr:fail.append('orig17 below control')
        if r.name in duplicates:fail.append('exact base P/G/C duplicate')
        reasons.append('; '.join(fail))
    out['reason']=reasons;out['eligible']=out.reason=='';out['orig_goals_met']=out.mera_orig_k==0
    out['family_eligibility']=['complete' if complete[own[n]] else 'UNKNOWN/unit-incomplete' for n in out.name]
    return out

def select48(selection,opened=(),path_of=None):
    complete=_family_complete(selection.name)
    for col in ('sharpe','sharpe_h1','sharpe_h2','sharpe_next','ret_calendar','wr_orig','mera_orig_k'):
        if not np.isfinite(np.asarray(selection[col],float)).all():raise ValueError('select48 nonfinite '+col)
    if selection['eligible'].dtype.kind!='b':raise ValueError('select48 eligible must be bool')
    named,none,dropped={},{},[]
    pts=G.all_by_name48()
    for fam in G.FAMILY_RU48:
        if not complete[fam]:none[fam]='UNKNOWN/unit-incomplete: all8 genuine dv+raw required';continue
        group=selection[selection.name.isin(G.family_nodes(fam)+[n[:-3] for n in G.family_nodes(fam)])]
        if not np.isfinite(np.asarray(group.K_orig_k,float)).all():raise ValueError('select48 nonfinite complete K')
        candidates=selection[(selection.fam==fam)&selection.eligible&selection.name.str.endswith('+dv')].copy()
        candidates['kk']=candidates.K_orig_k
        candidates['nsh']=-candidates.sharpe
        candidates['cx']=[pts[n].complexity() for n in candidates.name]
        for n in DOC14.order14(candidates):
            hit=None
            if path_of is not None:
                for other in opened:
                    overlap,corr=DOC14.overlap(path_of(n),path_of(other))
                    if min(overlap,corr)>=.99: hit=(other,overlap,corr);break
            if hit is None: named[fam]=n;break
            dropped.append((n,*hit))
        else:
            none[fam]='no eligible nonduplicate original-mean17 candidate'
    return named,none,dropped


def load_selection48(path,outcomes=None,*,saved_paths=None):
    """Strict saved boundary: CSV strings -> genuine bool/numbers, proven UNKNOWN K."""
    import json
    import cel_run48 as RUN
    namespace=RUN.validate_saved_paths48(saved_paths)
    frame=pd.read_csv(path,keep_default_na=False,dtype=str)
    columns=['num','name','fam','sharpe','sharpe_h1','sharpe_h2','sharpe_next','admitted','wr_t','mera_k','K_k','version','control_wr_orig','wr_orig','ret_calendar','lag_sharpe','lag_ret_calendar','lag_dd','lag_wr_orig','mera_orig_k','K_orig_k','reason','eligible','orig_goals_met','family_eligibility']
    if list(frame.columns)!=columns:raise ValueError('selection48 saved exact schema required')
    status=json.loads(namespace['OUTCOMES48'].read_text()) if outcomes is None else outcomes
    RUN.validate_saved_outcomes48(status,list(frame.name))
    census=json.loads(namespace['CENSUS48'].read_text())
    expected={k:v for k,v in status.items() if k!='completed'};expected['status']='TERMINAL_CENSUS_UNFINALIZED'
    if 'completed' in census or census!=expected:raise ValueError('selection48 missing/mismatched physical terminal census')
    for c in ('admitted','eligible','orig_goals_met'):
        if not frame[c].isin(['True','False']).all():raise ValueError('selection48 invalid saved bool '+c)
        frame[c]=pd.Series([x=='True' for x in frame[c]],index=frame.index,dtype=bool)
    strings={'name','fam','version','reason','family_eligibility'};flags={'admitted','eligible','orig_goals_met'}
    complete=_family_complete(frame.name);own={p.name:p.fam.rstrip('0') for p in G.krug48()}
    if not frame.name.is_unique or not set(frame.name)<=set(own):raise ValueError('selection48 saved names')
    points={p.name:p for p in G.krug48()}
    if list(frame.fam)!=[points[n].fam for n in frame.name] or not (frame.version==VERSION).all():raise ValueError('selection48 saved family/version schema')
    mask=np.asarray([complete[own[n]] for n in frame.name],bool)
    for c in set(columns)-strings-flags:
        values=frame[c].replace('',np.nan) if c in ('K_k','K_orig_k') else frame[c]
        frame[c]=pd.to_numeric(values,errors='raise');a=np.asarray(frame[c],float)
        if c in ('K_k','K_orig_k'):
            if not np.isfinite(a[mask]).all() or not np.isnan(a[~mask]).all():raise ValueError('selection48 saved known/UNKNOWN K '+c)
        elif not np.isfinite(a).all():raise ValueError('selection48 saved nonfinite '+c)
    expected_status=['complete' if complete[own[n]] else 'UNKNOWN/unit-incomplete' for n in frame.name]
    if list(frame.family_eligibility)!=expected_status or frame.loc[~mask,'eligible'].any():raise ValueError('selection48 family proof mismatch')
    return frame
