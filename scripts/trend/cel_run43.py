"""Round43 standard rows plus separate original-mean17 selection table."""
import numpy as np
import pandas as pd
import cel_grid43 as G
import cel_run as R
import cel_run13 as R13
import cel_run6 as R6
import cel_run9 as R9
import cel_run4 as R4
import cel_run32 as R32
import cel_metr as M
import cel_select43 as PICK
import cel_sel43 as S
import cel_run24 as R24

VOL43=R.CEL/'vol_krug43.json'
SELECTION43=R.CEL/'selection43.csv'

def add_k43(df,previous):
    out=df.copy()
    for col,key in [('K','mera'),('K_t','mera_t')]:
        values=dict(zip(out.name,out[key]))
        out[col]=[np.mean([values[n]]+[values[x] for x in G.neighbours_names(n)]) for n in out.name]
    out['admitted']=[M.admitted(r.sharpe,r.sharpe_h1,r.sharpe_h2,r.sharpe_next) for r in out.itertuples()]
    return out

def run_krug43(bundle,rate,previous,control_wr,log=print):
    # Card43: active TR17/overlap/close-high-age ideas, unchanged legacy metric columns.
    rows=[];stats={};orig={}
    reference=R13.wides13(bundle,G.all_by_name43()[G.S4X])[0]
    for i,pt in enumerate(G.krug43(),len(previous)+1):
        wc,wn=R13.wides13(bundle,pt)
        assert (abs(wc.P).sum(axis=1)/M.NT).max()<=1+1e-9
        orig[pt.name]=PICK.orig_share(wc,M.rows_of(wc,*R.WIN['full']))
        rows.append(dict(num=i,name=pt.name,strat=pt.strat,tf=pt.tf_label,params=pt.params,sides='L',filt=pt.filt,a=pt.a,b=pt.b,
                         **R6.eval6(wc,wn,rate,pt.strat),krug=43,fam=pt.fam,base=pt.base,wts=pt.wts,dd_port=R4.port_dd(wc)))
        mk,cache=R24.market_of(bundle,pt)
        used=M.rows_of(wc,*R.WIN['full'])
        per=M.ticker_rows(wc,used,__import__('cel_dannye').TICKERS)
        detail=[]
        for j,t in enumerate(__import__('cel_dannye').TICKERS):
            live=used&wc.M[:,j]&(abs(wc.P[:,j])>0)
            detail.append({'ticker':t,'days':int(live.sum()),'wr_orig_ticker':float(per.loc[per.ticker==t,'win_rate'].iloc[0])})
        net=(wc.G[used]-wc.C[used]).mean(axis=1)
        refnet=(reference.G[used]-reference.C[used]).mean(axis=1)
        duplicate=all(np.array_equal(getattr(wc,k)[used],getattr(reference,k)[used]) for k in ('P','G','C'))
        correlation=float(np.corrcoef(net,refnet)[0,1]) if min(np.std(net),np.std(refnet))>0 else None
        stats[pt.name]={**R32.point_stats32(bundle,pt,wc),**S.diagnostics(mk,pt,cache),**S.bar_weight_stats(mk,pt,cache),'individual':detail,'nominal_legacy_scale':float(wc.scale),
                        'sharpe_calendar':round(rows[-1]['sharpe']*np.sqrt(int(used.sum())/7/252),3),
                        'commission_total_pct':float(wc.C[used].mean(axis=1).sum()*100),
                        'base_net_correlation':correlation,'exact_base_duplicate':bool(duplicate)}
        log(f'{i-len(previous)}/24')
    df=R9.add_kal9(add_k43(pd.DataFrame(rows),previous)[R6.COLS6],previous)
    duplicates=[n for n,s in stats.items() if s['exact_base_duplicate']]
    return df,stats,PICK.selection43(df,control_wr,orig,duplicates)

def split43(df): return df[df.krug<43],df[df.krug==43]

