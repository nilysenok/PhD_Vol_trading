"""Full registered block accounting on already frozen artificial/approved arrays."""
from fractions import Fraction as Q
from collections import defaultdict
from numeric import Expression as E,binary,difference
from account18 import level,contrast
from composition import NAMES
from stats18 import weighted,MODELS,PAIRS,mean_diag,feature_diag,price_diag,Qh
from timeline import quarter
from registry import keys,attempt,repeat
from ratio18 import ratio
from coeff18 import record as coefficient_record


def generic(rows,menu,new,base=None):
    ni=MODELS.index(new);bi=MODELS.index(base)if base else ni
    out=[]
    for r in rows:
        a=r['answer'];source=r['source']if'source'in r else None
        f=a[menu][ni];g=a[menu][bi]
        active=Qh(r)
        out.append(dict(ticker=r['ticker'],date=r['s'],tp=r['tp'],y=binary(r['Y']),weight=r['weight'],
            pred={'one':{'new':f,'W':g}},mu={'new':a['mu'][ni],'W':a['mu'][bi]},active={'new':active,'W':active}))
    return out


def named_parts(rows,menu,new,base):
    ni,bi=map(MODELS.index,(new,base));groups=defaultdict(list);eligible=defaultdict(list);changed=set()
    for r in rows:
        a=r['answer'];f,g=map(binary,(a[menu][ni],a[menu][bi]));delta=difference(binary(r['Y']),f,g)*r['weight']
        groups[r['ticker'],quarter(r['s'])].append(r)
        ok=Qh(r)and a['mu'][ni]!=a['mu'][bi]
        if ok:eligible[r['ticker']].append(delta)
        if ok and f!=g:changed.add(r['ticker'])
    output={n:dict(P=E(),J_cov=E(),eligible_gain=sum(eligible[n],E()),eligible_changed=int(n in changed))for n in NAMES}
    for(n,q),rr in groups.items():
        mean=sum((binary(r['Y'])for r in rr),Q(0))/len(rr);j=[]
        for r in rr:
            a=r['answer'];f,g=map(binary,(a[menu][ni],a[menu][bi]));w=r['weight']
            output[n]['P']+=difference(mean,f,g)*w;j.append(w*(binary(r['Y'])-mean)*(1/g-1/f))
        output[n]['J_cov']+=E(parts=j)
    return output


def block(rows,queries,models,branch,block_name,outer,admitted=False):
    if not admitted:raise PermissionError('global18 prepare-PASS and evaluation permission required')
    rows=weighted(rows)
    selected=[k for k in keys()if k[:2]==(branch,block_name)]
    if rows is None:return [dict(key=k,values=dict(status='NA',reason='empty_eval_name'),attempts=attempt(k),repeat=repeat(k))for k in selected]
    values={};levels={};names={};contrasts={};dates={}
    for menu in ('S','C'):
        for m in MODELS:
            levels[menu,m],names[menu,m]=level(generic(rows,menu,m),'one','new')
            values['loss',menu+'_'+m,'ALL','none']=levels[menu,m]
        for new,base in PAIRS:
            rr=generic(rows,menu,new,base)
            result,nn,dt=contrast(rr,'one','new',{('one','new'):levels[menu,new],('one','W'):levels[menu,base]})
            rule=menu+':'+new+'/'+base;contrasts[menu,new,base]=result;dates[rule]=dt
            absolute=lambda e:e if e.sign()>=0 else-e
            selected_date=result['largest_date']
            result['max_date_share']=ratio(absolute(dt[selected_date]),sum((absolute(v)for v in dt.values()),E()))
            result.pop('concentration')
            values['contrast',rule,'ALL','none']=result
            if outer:
                np=named_parts(rows,menu,new,base)
                for n in NAMES:
                    v=dict(D=names[menu,base][n]['m17']-names[menu,new][n]['m17'],
                           within_gain=names[menu,base][n]['within']-names[menu,new][n]['within'],**np[n])
                    v['mean_gain']=v['D']*17;values['name',rule,n,'none']=v
                values['stability',rule,'ALL','none']=dict(max_date=result['largest_date'],without_max=result['without_largest'])
        for pair in PAIRS[:3]:
            for m in MODELS:values['price_diag',menu+':'+pair[0]+'/'+pair[1],'ALL',m]=price_diag(rows,menu,pair,m)
    for source in ('B','XP','T'):
        rr=[]
        for r in rows:
            f=r[source]
            rr.append(dict(ticker=r['ticker'],date=r['s'],tp=r['tp'],y=binary(r['Y']),weight=r['weight'],pred={'one':{'f':f}},mu={'f':f}))
        values['source_reference',source,'ALL','none']=level(rr,'one','f')[0]
    for m in MODELS:values['mean_diag','mu_'+m,'ALL','none']=mean_diag(rows,m)
    for new,base in PAIRS[:3]:
        values['action_interaction',new+'/'+base,'ALL','none']=dict(D=contrasts['S',new,base]['m17']-contrasts['C',new,base]['m17'])
    values['feature_diag','z_hat/z_bar','ALL','none']=feature_diag(queries)
    for n in NAMES:
        f=models[n]
        coefficient,sha=coefficient_record(f)
        values['fit','JOINT',n,'none']=dict(ready=f.ready,n=f.n,n_dates=f.dates,keys_sha=f.keys_sha,coefficient_reference=sha,moments_sha=f.moments_sha)
    out=[]
    for k in selected:
        b,bl,h,kind,rule,n,estimate=k
        out.append(dict(key=k,values=values[kind,rule,n,estimate],attempts=attempt(k),repeat=repeat(k)))
    assert len(out)==len(selected)
    return out
