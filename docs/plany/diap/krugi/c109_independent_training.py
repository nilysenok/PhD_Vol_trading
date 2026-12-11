"""Own C109 strict Jan/July selection, validation and immutable fit identities."""
import hashlib
import json
import math
import numbers
import pandas as pd
from c109_independent_fit import bin_features,target_ticks,fit_histogram
from c109_independent_ridge import fit_ridge

GROUPS=(('AFLT','IRAO','MGNT','MTSS','PHOR','TATN'),
        ('ALRS','LKOH','MOEX','NVTK','RTKM','VTBR'),
        ('HYDR','LSRG','MTLR','OGKB','SBER'))


def group_for(ticker):
    groups=[i for i,g in enumerate(GROUPS) if ticker in g]
    if len(groups)!=1:
        raise ValueError('ticker outside fixed groups')
    return groups[0]


def parameter_for(name,value=None):
    if name not in tuple(f'S{s}-{m}' for s in (5,6) for m in (1,2,3)):
        raise ValueError('unknown C109 centre')
    options={1:(730,365,1460),2:(0,-250000,250000),3:(150000,125000,175000)}[int(name[-1])]
    value=options[0] if value is None else value
    if isinstance(value,bool) or value not in options:
        raise ValueError('unregistered parameter')
    return int(value)


def selected_rows(samples,name,cutoff,group=None,ablation=False):
    rows=samples.to_dict('records') if isinstance(samples,pd.DataFrame) else list(samples)
    chosen=[]
    for r in rows:
        if r['centre_id']!=name or not r['defined'] or r['status']!='closed':
            continue
        if pd.Timestamp(r['signal_time'])<pd.Timestamp('2014-01-01'):
            continue
        if pd.isna(r['label_end']) or not pd.Timestamp(r['label_end'])<cutoff:
            continue
        if name.endswith('-3') and not ablation and group_for(r['ticker'])==group:
            continue
        chosen.append(r)
    chosen.sort(key=lambda r:(pd.Timestamp(r['signal_time']),r['ticker'],r['centre_id']))
    if len({r['sample_id'] for r in chosen})!=len(chosen):
        raise ValueError('duplicate paper identity')
    return chosen


def _encoded(rows,name):
    xs=[[r['x'+str(i)] for i in range(8)] for r in rows]
    ys=[r['y_exc'] for r in rows]
    finite=lambda v:isinstance(v,numbers.Real) and not isinstance(v,bool) and math.isfinite(float(v))
    if any(not all(finite(v) for v in x) for x in xs):
        return None
    if not all(finite(v) for v in ys):
        return None
    targets={'return':target_ticks(ys)}
    if name.endswith('-2'):
        u=[r['U'] for r in rows]
        if any(not isinstance(v,numbers.Integral) or isinstance(v,bool) for v in u):
            return None
        targets['utility']=[int(v)*1000000 for v in u]
    return bin_features(xs),targets


def vintage_weights(rows,cutoff,L=730):
    if not rows:
        return []
    ages=[(cutoff-pd.Timestamp(r['signal_time']).normalize()).days for r in rows]
    if min(ages)<0:
        raise ValueError('future vintage')
    buckets=[age//L for age in ages];oldest=max(buckets)
    return [1<<(oldest-h) for h in buckets]


def scientific(model):
    if model is None:
        return None
    keys=('kind','coefficients') if model['kind']=='ridge' else ('kind','f0','trees')
    return {k:model[k] for k in keys}


def model_identity(bundle,name,parameter,ablation):
    payload=dict(name=name,fit_cutoff=bundle['fit_cutoff'].isoformat(),
        group=bundle['group'],parameter=parameter,ablation=bool(ablation),
        selected_ids=bundle['selected_ids'],
        models={h:scientific(m) for h,m in bundle['models'].items()})
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def fit_cutoff(samples,name,cutoff,*,group=None,parameter=None,ablation=False):
    cutoff=pd.Timestamp(cutoff);parameter=parameter_for(name,parameter)
    if cutoff!=cutoff.normalize() or (cutoff.month,cutoff.day) not in ((1,1),(7,1)):
        raise ValueError('exact Jan1/Jul1 cutoffs only')
    if name.endswith('-3') and not ablation and (isinstance(group,bool) or group not in (0,1,2)):
        raise ValueError('mandatory heldout group')
    if (not name.endswith('-3') or ablation) and group is not None:
        raise ValueError('group applies only to complement model')
    rows=selected_rows(samples,name,cutoff,group,ablation)
    result=dict(name=name,parameter=parameter,ablation=bool(ablation),
        year=cutoff.year,fit_cutoff=cutoff,group=group,valid=False,
        reason='invalid_selected',n=len(rows),selected_ids=[r['sample_id'] for r in rows],
        label_ends=[r['label_end'] for r in rows],models={'return':None},model_id=None,
        weights=[None]*len(rows),age_buckets=[None]*len(rows),
        fit_id=f'{name}:{cutoff.isoformat()}:{group}',target_ticks={})
    if name.endswith('-2'):
        result['models']['utility']=None
    result['model_id']=model_identity(result,name,parameter,ablation)
    encoded=_encoded(rows,name)
    if encoded is None:
        return result
    bins,targets=encoded
    result.update(bins=bins,target_ticks=targets)
    if len(rows)<1000:
        result['reason']='cold_train';return result
    weights=vintage_weights(rows,cutoff,parameter) if name.endswith('-1') and not ablation else [1]*len(rows)
    for head,ticks in targets.items():
        result['models'][head]=fit_ridge(bins,ticks) if name.endswith('-3') else fit_histogram(bins,ticks,weights=weights)
    result.update(valid=True,reason='valid',weights=weights,
        age_buckets=[(cutoff-pd.Timestamp(r['signal_time']).normalize()).days//parameter
                     for r in rows] if name.endswith('-1') and not ablation else [None]*len(rows))
    result['model_id']=model_identity(result,name,parameter,ablation)
    return result


def train_schedule(samples,name,years,*,observed_times,parameter=None,ablation=False):
    observed=pd.DatetimeIndex(observed_times).sort_values().unique();result=[]
    groups=range(3) if name.endswith('-3') and not ablation else (None,)
    for year in sorted(set(int(y) for y in years)):
        if year<2015:
            raise ValueError('policy year before2015')
        for group in groups:
            jan=_request(samples,name,pd.Timestamp(year,1,1),observed,group,parameter,ablation)
            result.append(jan)
            july=pd.Timestamp(year,7,1)
            if jan['reason']=='cold_train' and any((observed>=july)&(observed.year==year)):
                result.append(_request(samples,name,july,observed,group,parameter,ablation))
    return sorted(result,key=lambda b:(b['fit_cutoff'],-1 if b['group'] is None else b['group']))


def _request(samples,name,cutoff,observed,group,parameter,ablation):
    future=observed[(observed>=cutoff)&(observed.year==cutoff.year)]
    if not len(future):
        parameter=parameter_for(name,parameter)
        models={'return':None,'utility':None} if name.endswith('-2') else {'return':None}
        result=dict(name=name,parameter=parameter,ablation=bool(ablation),
            year=cutoff.year,fit_cutoff=cutoff,group=group,request_time=pd.NaT,
            valid=False,reason='not_requested',n=0,selected_ids=[],label_ends=[],models=models,
            model_id=None,weights=[],age_buckets=[],target_ticks={},
            fit_id=f'{name}:{cutoff.isoformat()}:{group}')
        result['model_id']=model_identity(result,name,parameter,ablation)
        return result
    result=fit_cutoff(samples,name,cutoff,group=group,parameter=parameter,ablation=ablation)
    result['request_time']=pd.Timestamp(future[0])
    return result


def bundle_at(schedule,time,group=None):
    time=pd.Timestamp(time)
    eligible=[b for b in schedule if b['year']==time.year and b['group']==group
        and b['fit_cutoff']<=time and pd.notna(b.get('request_time')) and b['request_time']<=time]
    return max(eligible,key=lambda b:b['fit_cutoff']) if eligible else None
