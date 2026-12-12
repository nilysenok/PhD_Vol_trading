"""Versioned original-mean17 selection; never replaces historical columns."""
import numpy as np
import pandas as pd
import cel_grid45 as G
import cel_metr as M
import cel_dannye as D
import cel_doc14 as DOC14

VERSION='orig17-calendar-v1'

def orig_share(w,rows):
    per=M.ticker_rows(w,rows,D.TICKERS)
    if set(per.ticker)!=set(D.TICKERS) or len(per)!=17:
        raise ValueError('orig17 requires all17 eligible ticker histories; no fabricated rows')
    return float(per.win_rate.mean())

def selection45(df,control_wr,orig_values=None,duplicates=()):
    if not np.isfinite(control_wr): raise ValueError('control wr must be measured exactly')
    df=df.copy()
    for col in ('sharpe','sharpe_h1','sharpe_h2','sharpe_next','wr_t','mera_k','K_k','ret_k','lag_sharpe','lag_dd'):
        df[col]=np.asarray(df[col],float)
        if not np.isfinite(df[col]).all():raise ValueError('selection45 nonfinite '+col)
    out=df[['num','name','fam','sharpe','sharpe_h1','sharpe_h2','sharpe_next','admitted','wr_t','mera_k','K_k']].copy()
    out['version']=VERSION
    out['control_wr_orig']=control_wr
    out['wr_orig']=np.asarray([orig_values[n] if orig_values is not None else v for n,v in zip(df.name,df.wr)],float)
    if not np.isfinite(out.wr_orig).all():raise ValueError('selection45 nonfinite orig17')
    out['ret_calendar']=df['ret_k'].values
    out['lag_sharpe']=df['lag_sharpe'].values
    out['lag_ret_calendar']=np.maximum(0,(14.8-out.ret_calendar)/14.8)
    out['lag_dd']=df['lag_dd'].values
    out['lag_wr_orig']=np.maximum(0,(52.2-out.wr_orig)/52.2)
    out['mera_orig_k']=out[['lag_sharpe','lag_ret_calendar','lag_dd','lag_wr_orig']].max(axis=1)
    measures=dict(zip(out.name,out.mera_orig_k))
    out['K_orig_k']=[float(np.mean([measures[n]]+[measures[x] for x in G.neighbours_names(n)])) for n in out.name]
    reasons=[]
    for r in out.itertuples():
        fail=[]
        if not r.admitted: fail.append('admitted/next')
        if min(r.sharpe,r.sharpe_h1,r.sharpe_h2)<.92: fail.append('Sharpe whole/halves')
        if r.ret_calendar<14.8: fail.append('calendar income')
        if r.wr_orig<control_wr: fail.append('orig17 below control')
        if r.name in duplicates: fail.append('exact base P/G/C duplicate')
        reasons.append('; '.join(fail))
    out['reason']=reasons;out['eligible']=out.reason==''
    out['orig_goals_met']=out.mera_orig_k==0
    return out

def select45(selection,opened=(),path_of=None):
    for col in ('sharpe','sharpe_h1','sharpe_h2','sharpe_next','ret_calendar','wr_orig','mera_orig_k','K_orig_k'):
        if not np.isfinite(np.asarray(selection[col],float)).all():raise ValueError('select45 nonfinite '+col)
    named,none,dropped={},{},[]
    pts=G.all_by_name45()
    for fam in G.FAMILY_RU45:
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

