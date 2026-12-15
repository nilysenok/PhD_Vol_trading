"""Full registered R17 accounting. Inputs must be separately frozen before labels."""
from fractions import Fraction as Q
from numeric import Expression as E
from timeline import NAMES
from account_r17 import RULES,PAIRS,weights,score_level,score_contrast,mean_diagnostics,feature_diagnostics,decision


def score(rows,queries,models,outer):
    if {r['ticker']for r in rows}!=set(NAMES):return empty_score(queries,models,outer)
    rows=weights(rows)
    levels={r:score_level(rows,r)for r in RULES}
    contrasts={p:score_contrast(rows,*p)for p in PAIRS}
    means=[mean_diagnostics(rows,i)for i in range(3)]
    ans=[]
    def add(kind,rule,values,ticker='ALL',attempts=0):
        ans.append(dict(kind=kind,rule=rule,ticker=ticker,attempts=attempts,full_openings=0,test2019_openings=0,values=values))
    for r in RULES:add('loss',r,levels[r][0],attempts=1)
    for r in ('B','XP','T'):add('source_reference',r,score_level(rows,r)[0])
    for new,base in PAIRS:
        stats,names,dt=contrasts[new,base];rule=new+'/'+base
        add('contrast',rule,stats)
        if outer:
            for name in NAMES:
                v=names[name]
                add('name',rule,dict(**v,mean_name=v['m17']*17),name)
            add('stability',rule,dict(max_date=stats['largest_date'],without_max=stats['without_largest'],concentration=stats['concentration']))
    for i,k in enumerate(('0','1','E')):add('mean_diag','mu'+k,means[i])
    add('feature_diag','b',feature_diagnostics(queries,models))
    for a,b,c,d in [('S1','S0','C1','C0'),('S1','SE','C1','CE')]:
        add('action_interaction',a+'/'+b+'-'+c+'/'+d,dict(value=contrasts[a,b][0]['m17']-contrasts[c,d][0]['m17']))
    for name in NAMES:add('fit','joint',models[name],name)
    status,reason=decision(rows,models,outer,contrasts,means)
    dates=[dict(rule=a+'/'+b,tp=day,gain=gain)for(a,b),(_,__,dt)in contrasts.items()for day,gain in sorted(dt.items())]if outer else[]
    return ans,dict(status=status,reason=reason),dates


def empty_score(queries,models,outer):
    out=[]
    def add(kind,rule,ticker='ALL',attempts=0):
        out.append(dict(kind=kind,rule=rule,ticker=ticker,attempts=attempts,full_openings=0,test2019_openings=0,values=dict(status='unavailable',reason='empty_eval_name')))
    for r in RULES:add('loss',r,attempts=1)
    for r in ('B','XP','T'):add('source_reference',r)
    for a,b in PAIRS:
        add('contrast',a+'/'+b)
        if outer:
            add('stability',a+'/'+b)
            for n in NAMES:add('name',a+'/'+b,n)
    for r in ('mu0','mu1','muE'):add('mean_diag',r)
    add('feature_diag','b')
    for r in ('S1/S0-C1/C0','S1/SE-C1/CE'):add('action_interaction',r)
    for n in NAMES:add('fit','joint',n)
    return out,dict(status='unavailable',reason='empty_eval_name'),[]
