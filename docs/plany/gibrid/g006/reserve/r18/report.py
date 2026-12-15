"""Exactly the registered 1728 rows; no additional models/slices."""
from collections import Counter
from constants import ESTIMATES,RULES,COMPARISONS,NAMES
from scores import available,score,contrast,mean_diagnostic,feature_diagnostic,mean_gain,action_interaction
from price import diagnostic
from exports import serialize
from status import decision,verdict,row_q,row_u

SCORE_FIELDS=('qlike','mse','mae','rmse','day','within')
MEAN_FIELDS=('MSE_Y','MSE_q','MSE_D','bias_Y','bias_q','bias_D')
CONTRAST_FIELDS=('D','P','J_cov','within_gain','eligible_gain','gain','harm','up_gain','up_harm',
                 'down_gain','down_harm','without_max','max_date_share','mean_gain_Y','mean_gain_D')


def missing(fields):return dict(dict.fromkeys(fields),reason='empty_eval_name')


def entry(branch,block,kind,rule,ticker='ALL',estimate='none',**values):
    return dict(branch=branch,block=block,h=22,kind=kind,rule=rule,ticker=ticker,estimate=estimate,
                attempts=int(kind=='loss'),repeat=int(kind=='loss' and rule in ('S_R','C_R')),
                full_openings=0,test2019_openings=0,source='R18 frozen K621/A558 early',**serialize(values))


def aggregate(blocks,coefficient_sha='synthetic'):
    ledger=[];decisions=[];dates=[];coverage=[];features=[];prices=[]
    for (branch,block),bundle in blocks.items():
        rows,fits=bundle['rows'],bundle['fits'];outer=block==branch[1:];good=available(rows)
        for rule in RULES:ledger.append(entry(branch,block,'loss',rule,**(score(good,rule) if good else missing(SCORE_FIELDS))))
        for rule in ('B','XP','T'):
            ledger.append(entry(branch,block,'source_reference',rule,**(score(good,rule) if good else missing(SCORE_FIELDS))))
        for key in ESTIMATES:
            ledger.append(entry(branch,block,'mean_diag','mu_'+key,**(mean_diagnostic(good,key) if good else missing(MEAN_FIELDS))))
        contrasts={}
        for menu in ('S','C'):
            for new,base in COMPARISONS:
                a,b=menu+'_'+new,menu+'_'+base;label=menu+':'+new+'/'+base
                values=contrast(good,a,b) if good else None
                if values:values[0].update(mean_gain(good,a,b))
                contrasts[a,b]=values
                ledger.append(entry(branch,block,'contrast',label,**(values[0] if values else missing(CONTRAST_FIELDS))))
                if outer:
                    for name in NAMES:
                        data=values[1][name] if values else missing(('D','P','J_cov','within_gain','mean_gain','eligible_gain'))
                        ledger.append(entry(branch,block,'name',label,name,**data))
                    data={k:values[0][k] for k in ('max_date','max_date_share','without_max')} if values else missing(('max_date_share','without_max'))
                    ledger.append(entry(branch,block,'stability',label,**data))
                    if values:
                        dates.extend(dict(branch=branch,block=block,h=22,menu=menu,comparison=new+'/'+base,tp=day,
                                          **serialize(dict(D=value))) for day,value in values[2].items())
        for base in ('R','E','L'):
            data=dict(D=action_interaction(good,'S_'+base,'C_'+base)) if good else missing(('D',))
            ledger.append(entry(branch,block,'action_interaction','J/'+base,**data))
        for menu in ('S','C'):
            for base in ('R','E','L'):
                for estimate in ESTIMATES:
                    data=diagnostic(good,menu+'_J',menu+'_'+base,estimate)
                    ledger.append(entry(branch,block,'price_diag',menu+':J/'+base,estimate=estimate,**data))
                    prices.append(dict(branch=branch,block=block,h=22,menu=menu,comparison='J/'+base,estimate=estimate,**serialize(data)))
        fd=feature_diagnostic(rows,fits);features.append(dict(branch=branch,block=block,h=22,**serialize(fd)))
        ledger.append(entry(branch,block,'feature_diag','z_hat/z_bar',**fd))
        for name,f in fits.items():
            ledger.append(entry(branch,block,'fit','JOINT',name,n=f.n,n_dates=f.dates,ready=f.ready,
                                coefficient_file='coefficients.csv.gz',coefficient_sha256=coefficient_sha,
                                cut=f.cut,last_s=f.last_s,last_tp=f.last_tp,train_keys_sha256=f.keys_sha))
        d=decision(good,fits,contrasts,outer);decisions.append(dict(branch=branch,block=block,h=22,outer=int(outer),**d))
        coverage.append(dict(stage='evaluate',branch=branch,block=block,h=22,n_query=len(rows),
                             n_eval=sum(r['status']=='ok' for r in rows),n_readyT=sum(r['ready_T'] for r in rows),
                             n_ready_meta=sum(r['ready_meta'] for r in rows),n_active=sum(r['active'] for r in rows),
                             n_Qh=sum(row_q(r) for r in rows),n_Uh=sum(row_u(r) for r in rows),
                             n_Uh_names=len({r['ticker'] for r in rows if row_u(r)}),
                             n_Q=sum(row_q(r) and r['status']=='ok' for r in rows),
                             n_U=sum(row_u(r) and r['status']=='ok' for r in rows),
                             n_U_names=len({r['ticker'] for r in rows if row_u(r) and r['status']=='ok'}),label_counts=str(dict(Counter(r['status'] for r in rows)))))
    expected=dict(loss=144,source_reference=54,contrast=216,name=408,mean_diag=72,feature_diag=18,
                  action_interaction=54,stability=24,fit=306,price_diag=432)
    if len(ledger)!=1728 or Counter(r['kind'] for r in ledger)!=expected:raise ValueError('registered 1728 scope')
    if sum(r['attempts'] for r in ledger)!=144 or sum(r['repeat'] for r in ledger)!=36:raise ValueError('144 attempts/36 replay')
    keys=[tuple(r[k] for k in ('branch','block','h','kind','rule','ticker','estimate')) for r in ledger]
    if len(set(keys))!=1728:raise ValueError('ledger duplicate keys')
    return dict(ledger=ledger,decision=decisions,verdict=verdict(decisions),dates=dates,coverage=coverage,
                feature_prediction=features,price_diagnostics=prices)
