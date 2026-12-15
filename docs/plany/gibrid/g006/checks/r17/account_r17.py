"""R17 exact accounting on frozen in-memory predictions; no file loader."""
from collections import Counter
from fractions import Fraction as Q
from numeric import Expression as E,binary
from accounting import level,contrast
from timeline import structural

RULES=('S0','S1','SE','C0','C1','CE')
PAIRS=(('S1','S0'),('S1','SE'),('SE','S0'),('C1','C0'),('C1','CE'),('CE','C0'))
INDEX={'0':0,'1':1,'E':2}

def weights(rows):
    counts=Counter(r['ticker']for r in rows)
    if len(counts)!=17:raise ValueError('evaluation lacks a name')
    return [dict(r,weight=Q(1,17*counts[r['ticker']]))for r in rows]

def fields(r,rule):
    if rule in ('B','XP','T'):return r[rule],r[rule]
    i=INDEX[rule[-1]]
    return r['answer'][rule[0]][i],r['answer']['mu'][i]

def score_level(rows,rule):
    rr=[]
    for r in rows:
        f,m=fields(r,rule)
        rr.append(dict(ticker=r['ticker'],date=r['s'],tp=r['tp'],y=binary(r['Y']),weight=r['weight'],pred={'one':{'f':f}},mu={'f':m}))
    return level(rr,'one','f')

def score_contrast(rows,new,base):
    rr=[]
    for r in rows:
        f,m=fields(r,new);g,n=fields(r,base)
        active=structural(r,r['answer'])
        rr.append(dict(ticker=r['ticker'],date=r['s'],tp=r['tp'],y=binary(r['Y']),weight=r['weight'],
                       pred={'pair':{'new':f,'W':g}},mu={'new':m,'W':n},active={'new':active,'W':active}))
    left,ln=level(rr,'pair','new');right,rn=level(rr,'pair','W')
    result,names,dates=contrast(rr,'pair','new',{('pair','new'):left,('pair','W'):right})
    details={n:{k:rn[n][k]-ln[n][k]for k in ln[n]}for n in ln}
    return result,details,dates

def mean_diagnostics(rows,i):
    ans={k:[]for k in ('MSE_Y','MSE_q','MSE_D','bias_Y','bias_q','bias_D')}
    for r in rows:
        b,xp,y,m=map(binary,(r['B'],r['XP'],r['Y'],r['answer']['mu'][i]))
        e=m-y;q=e/b;a=1-b/xp;w=r['weight']
        for k,v in [('MSE_Y',e*e),('MSE_q',q*q),('MSE_D',a*a*q*q),('bias_Y',e),('bias_q',q),('bias_D',a*q)]:ans[k].append(w*v)
    def exact_sum(values):
        while len(values)>1:
            values=[sum(values[j:j+2],Q(0))for j in range(0,len(values),2)]
        return values[0]if values else Q(0)
    return {k:exact_sum(v)for k,v in ans.items()}

def feature_diagnostics(rows,models):
    valid=[r for r in rows if r['ready_T']and r['answer']['ready_meta']]
    counts=Counter(r['ticker']for r in valid)
    if len(counts)!=17:return dict(status='unavailable',reason='empty_name')
    mse=constant=zero=Q(0)
    for r in valid:
        b=r['answer']['b'];pred=r['answer']['bhat'];w=Q(1,17*counts[r['ticker']])
        mse+=w*(b-pred)**2;constant+=w*(b-models[r['ticker']].avg[2])**2
        zero+=w*int(b==pred)
    return dict(status='available',mse=mse,constant=constant,gain=constant-mse,
                residual_energy=mse,zero_fraction=zero,R2=1-mse/constant if constant else None,
                reason=''if constant else'zero_constant_error')

def support(rows,models,outer):
    if not all(m.ready for m in models.values()):return 'unavailable','meta_history'
    q=[r for r in rows if structural(r,r['answer'])]
    u=[r for r in q if r['answer']['eta']!=0]
    if not q or not u:return 'unavailable','no_Q_or_U'
    if outer and len({r['ticker']for r in u})<9:return 'insufficient_support','U_names'
    return 'available',''

def decision(rows,models,outer,contrasts,diags):
    status,reason=support(rows,models,outer)
    if status!='available':return status,reason
    winning=[]
    for new,base in PAIRS[:2]:
        stats,names,dates=contrasts[new,base]
        i,j=INDEX[new[-1]],INDEX[base[-1]]
        ok=(stats['m17']-Q(1,10**10)).sign()>0 and stats['J'].sign()>0 and stats['eligible_gain'].sign()>0
        ok&=diags[j]['MSE_Y']>diags[i]['MSE_Y']and diags[j]['MSE_D']>diags[i]['MSE_D']
        if outer:ok&=stats['within'].sign()>0 and stats['without_largest'].sign()>0
        if not ok:return 'fail','numeric_criterion'
        changed={r['ticker']for r in rows if structural(r,r['answer'])and r['answer']['mu'][i]!=r['answer']['mu'][j]and fields(r,new)[0]!=fields(r,base)[0]}
        winning.append({n for n in changed if(names[n]['m17']*17-Q(1,10**10)).sign()>0})
    if outer and len(winning[0]&winning[1])<9:return 'fail','common_changed_winning_names'
    return 'pass',''

def verdict(states,outer,required):
    # states are inner block status strings; unavailable is not a supported block.
    if outer=='unavailable'or sum(s!='unavailable'for s in states)<required:return 'unavailable'
    if outer=='insufficient_support':return outer
    return 'pass'if outer=='pass'and states.count('pass')>=required else'fail'
