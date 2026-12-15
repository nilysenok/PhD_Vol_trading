"""Fixed 900-row registry, six policies; no optional selection or new slices."""
from collections import defaultdict,Counter
from numeric import I
from scores import available,score,contrast,mean_diagnostic,feature_diagnostic,serialize,mean_gain,action_interaction
from status import decision,verdict
from model import RULES,NAMES

PAIRS=(('S1','S0'),('S1','SE'),('SE','S0'),('C1','C0'),('C1','CE'),('CE','C0'))


def entry(branch,block,kind,rule,ticker='ALL',**data):
    return dict(branch=branch,block=block,h=22,kind=kind,rule=rule,ticker=ticker,
                attempts=int(kind=='loss'),full_openings=0,test2019_openings=0,
                source='R17 frozen K621 h22',**serialize(data))


def fit_record(f):
    out=dict(n=f.n,n_dates=f.dates,ready=int(f.ready),cut=f.cut,last_s=f.last_s,last_tp=f.last_tp)
    if not f.ready:return dict(out,reason='cold_n_lt22')
    out.update(normal_beta0_error=0,normal_beta1_error=0,normal_gamma_error=0,
               C_num=str(f.C.numerator),C_den=str(f.C.denominator),C=float(f.C),
               var_b_num=str(f.var_b.numerator),var_b_den=str(f.var_b.denominator),
               ranks='/'.join(map(str,f.ranks)))
    for name,value in [('qbar',f.qbar),('bbar',f.bbar),*[(f'xbar{j}',v) for j,v in enumerate(f.xbar)],
                       *[(f'beta0_{j}',v) for j,v in enumerate(f.beta0)],
                       *[(f'beta1_{j}',v) for j,v in enumerate(f.beta1)],
                       *[(f'gamma{j}',v) for j,v in enumerate(f.gamma)]]:
        out[name+'_num']=str(value.numerator);out[name+'_den']=str(value.denominator)
    return out


def aggregate(blocks):
    ledger=[];decisions=[];dates=[];coverage=[];feature=[]
    for (branch,block),bundle in blocks.items():
        rows=bundle['rows'];fits=bundle['fits'];outer=block==branch[1:]
        good=available(rows)
        bad=dict(reason='unavailable')
        for rule in RULES:
            data=score(good,rule) if good else bad
            ledger.append(entry(branch,block,'loss',rule,**data))
        for rule in ('B','XP','T'):
            data=score(good,rule) if good else bad
            ledger.append(entry(branch,block,'source_reference',rule,**data))
        means={k:mean_diagnostic(good,k) if good else bad for k in ('0','1','E')}
        for key,data in means.items():ledger.append(entry(branch,block,'mean_diag','mu'+key,**data))
        contrasts={}
        for new,base in PAIRS:
            values=contrast(good,new,base) if good else None
            if values:values[0].update(mean_gain(good,new,base))
            contrasts[new,base]=values
            ledger.append(entry(branch,block,'contrast',new+'/'+base,**(values[0] if values else bad)))
            if outer:
                for name in NAMES:
                    data=values[1][name] if values else bad
                    ledger.append(entry(branch,block,'name',new+'/'+base,name,**data))
                if values:
                    c=values[0]
                    ledger.append(entry(branch,block,'stability',new+'/'+base,
                                        max_date=c['max_date'],without_max=c['without_max']))
                    dates.extend(dict(branch=branch,block=block,h=22,rule=new+'/'+base,tp=day,
                                      **serialize(dict(gain=v))) for day,v in values[2].items())
                else:ledger.append(entry(branch,block,'stability',new+'/'+base,**bad))
        for base,cbase in (('S0','C0'),('SE','CE')):
            a,b=contrasts['S1',base],contrasts['C1',cbase]
            data=dict(D=action_interaction(good,base,cbase)) if a and b else bad
            ledger.append(entry(branch,block,'action_interaction',base,**data))
        fd=feature_diagnostic(rows,fits)
        feature.append(dict(branch=branch,block=block,h=22,**serialize(fd)))
        ledger.append(entry(branch,block,'feature_diag','bhat/bbar',**fd))
        for name in NAMES:ledger.append(entry(branch,block,'fit','JOINT',name,**fit_record(fits[name])))
        d=decision(good,fits,contrasts,means,outer)
        decisions.append(dict(branch=branch,block=block,h=22,outer=int(outer),**d))
        for status,n in Counter(r['status'] for r in rows).items():
            coverage.append(dict(branch=branch,block=block,h=22,status=status,n=n))
    expected=dict(loss=108,source_reference=54,contrast=108,name=204,mean_diag=54,
                  feature_diag=18,action_interaction=36,stability=12,fit=306)
    if Counter(r['kind'] for r in ledger)!=expected or len(ledger)!=900:
        raise ValueError('registered 900-row scope mismatch')
    if sum(r['attempts'] for r in ledger)!=108 or len(decisions)!=18:
        raise ValueError('attempt/decision scope mismatch')
    return dict(ledger=ledger,dates=dates,decision=decisions,verdict=verdict(decisions),
                coverage=coverage,feature_prediction=feature)
