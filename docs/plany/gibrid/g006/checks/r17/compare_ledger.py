"""One-to-one audit of all900 rows using frozen own fields and registered diagnostics."""
from fractions import Fraction as Q
from source import HERE
from evaluate_run import load
from compare_forecasts import author
from compare_util import scalar,equal,issues,problem,format_notes
from storage import write


def key(r):
    kind=r['kind'];rule=r['rule']
    if kind=='fit':rule=rule.upper()
    if kind=='feature_diag'and rule=='b':rule='bhat/bbar'
    if kind=='action_interaction':rule={'S1/S0-C1/C0':'S0','S1/SE-C1/CE':'SE'}.get(rule,rule)
    return r['branch'],r['block'],str(r['h']),kind,rule,r['ticker']

def scaled(x,n):
    return dict(value=x['value']*n,lo=str(Q(x['lo'])*n),hi=str(Q(x['hi'])*n),sign=x['sign'])

def audit():
    rows={key(r):r for r in load(HERE/'own_eval_balanced/ledger.jsonl.gz')}
    extras={key(r):r['values']for r in load(HERE/'REGISTERED_EXTRAS.jsonl.gz')}
    rmse={key(r):r['corrected_rmse']for r in load(HERE/'RMSE_FIX.jsonl.gz')}
    coeff={(r['branch'],r['block'],r['ticker']):r for r in author('coefficients')}
    allmeans={(r['branch'],r['block'],r['rule']):r['values']for r in rows.values()if r['kind']=='mean_diag'}
    count=0;kinds={}
    for r in author('R17_EARLY_LEDGER'):
        k=key(r);o=rows.pop(k);v=o['values'];extra=extras.get(k,{});kind=r['kind'];count+=1
        kinds[kind]=kinds.get(kind,0)+1
        assert r['source']
        for field in ('attempts','full_openings','test2019_openings'):equal(o[field],int(r[field]),k,field)
        mapping={};ints={};strings={}
        if kind in ('loss','source_reference'):
            mapping={a:v[b]for a,b in [('qlike','m17'),('mse','mse'),('mae','mae'),('day','day'),('within','within')]}
            mapping['rmse']=rmse[k];ints['n']=extra['n']
        elif kind=='mean_diag':
            mapping=v;ints=extra
        elif kind=='contrast':
            mapping={a:v[b]for a,b in [('D','m17'),('P','P'),('J','J'),('within_gain','within'),('eligible_gain','eligible_gain'),('gain','gain'),('harm','harm'),('without_max','without_largest')]}
            mapping.update(extra);mapping['max_date_share']=0 if v['concentration']is None else v['concentration']
            strings['max_date']=v['largest_date']
            ints={a:v[b]for a,b in [('eligible_rows','eligible_rows'),('eligible_names','eligible_names'),('changed_rows','changed_rows'),('up','increases'),('down','decreases')]}
            new,base=r['rule'].split('/')
            mm=lambda f:allmeans[r['branch'],r['block'],'mu'+f[-1]]
            mapping['mean_gain_Y']=Q(mm(base)['MSE_Y'])-Q(mm(new)['MSE_Y'])
            mapping['mean_gain_D']=Q(mm(base)['MSE_D'])-Q(mm(new)['MSE_D'])
        elif kind=='name':
            mapping={a:v[b]for a,b in [('D','m17'),('within_gain','within')]}
            mapping['mean_gain']=scaled(v['m17'],17)
            mapping.update({a:extra[a]for a in ('P','J','eligible_gain')});ints['eligible_changed']=extra['eligible_changed']
        elif kind=='action_interaction':mapping['D']=v['value']
        elif kind=='stability':mapping['without_max']=v['without_max'];strings['max_date']=v['max_date']
        elif kind=='fit':
            row=coeff[r['branch'],r['block'],r['ticker']]
            for field,value in row.items():equal(value,r[field],k,'duplicate_'+field)
            continue
        elif kind=='feature_diag':
            mapping={a:v.get(b)for a,b in [('mse_pred','mse'),('mse_constant','constant'),('gain','gain'),('residual_mse','residual_energy'),('zero_fraction','zero_fraction'),('R2','R2')]}
            ints=extra
            if v.get('status')=='unavailable':
                if not r['reason']:problem(k,'reason','missing_NA_reason')
            elif v.get('reason')=='zero_constant_error':equal('zero_constant_error',r['reason'],k,'reason')
        else:raise AssertionError(kind)
        for field,value in mapping.items():scalar(value,r,field,k)
        for field,value in ints.items():
            if r[field]=='' and kind=='feature_diag'and v.get('status')=='unavailable':
                assert r['reason']
                format_notes.append(dict(key=k,field=field,kind='cold_counter_NA_own_zero'))
            elif r[field]=='':problem(k,field,'counter_NA',value,None)
            else:equal(value,int(r[field]),k,field)
        for field,value in strings.items():equal(value,r[field],k,field)
    assert count==900 and not rows
    return dict(rows=count,kinds=kinds,attempts=108,rmse_corrected_fields=len(rmse),issues=len(issues))

if __name__=='__main__':
    result=audit();write(HERE/'LEDGER_ISSUES_INITIAL.jsonl.gz',issues);write(HERE/'LEDGER_RESULT_INITIAL.jsonl.gz',[result]);print(result)
    if issues:raise AssertionError('ledger differences '+str(len(issues)))
