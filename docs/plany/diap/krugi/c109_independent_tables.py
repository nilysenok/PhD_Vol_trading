"""Lossless C109 evidence publication: arbitrary integers become strings BEFORE frames."""
import json
import math
import numbers
import pandas as pd
from c109_independent_fit import bin_features


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def decimal(value):
    if value is None:
        return None
    if not isinstance(value,numbers.Integral) or isinstance(value,bool):
        raise ValueError('lossless exact integer publication required')
    return str(int(value))


def parse_decimal(value):
    if not isinstance(value,str):
        raise ValueError('canonical decimal string required')
    integer=int(value)
    if str(integer)!=value:
        raise ValueError('noncanonical integer string')
    return integer


def model_tables(schedule,samples):
    fits=[];models=[];selected=[];trace=[];moments=[]
    by_id={r['sample_id']:r for r in samples.to_dict('records')}
    fit_fields=('name','year','fit_cutoff','request_time','group','valid','reason','n','model_id','fit_id','parameter','ablation')
    for bundle in schedule:
        fits.append({k:bundle[k] for k in fit_fields})
        for head,model in bundle['models'].items():
            models.append(dict(model_id=bundle['model_id'],head=head,model_json=canonical(model)))
            selected.extend(_selected(bundle,head,by_id))
            if model is not None and model['kind']=='ridge':
                moments.append(dict(model_id=bundle['model_id'],head=head,matrix_json=canonical(model['matrix']),
                    rhs_json=canonical(model['rhs']),coefficients_json=canonical(model['coefficients'])))
            elif model is not None:
                for node in model['trace']:
                    record=dict(model_id=bundle['model_id'],head=head)
                    for k,v in node.items():
                        if k in ('sum','membership'):
                            continue
                        record[k]=decimal(v) if k in ('count','weight_sum','residual_sum','gain_numerator','gain_denominator','leaf') else v
                    trace.append(record)
    return dict(model_fits=pd.DataFrame(fits),model_models=pd.DataFrame(models),
        model_selected=pd.DataFrame(selected,columns=_selected_columns()),
        model_trace=pd.DataFrame(trace,columns=['model_id','head','stage','path','count','weight_sum',
            'residual_sum','membership_sha256','feature','boundary','gain_numerator','gain_denominator','leaf']),
        ridge_moments=pd.DataFrame(moments,columns=['model_id','head','matrix_json','rhs_json','coefficients_json']))


def _selected_columns():
    return ['fit_id','name','selected_order','sample_id','signal_time','ticker','centre_id','label_end','y_exc','U',
            'target_ticks','weight','age_bucket','fit_cutoff','group','year','model_id','head']+[
            'x'+str(i) for i in range(8)]+['b'+str(i) for i in range(8)]


def _selected(bundle,head,by_id):
    result=[]
    for i,identifier in enumerate(bundle['selected_ids']):
        sample=by_id[identifier];x=[sample['x'+str(j)] for j in range(8)]
        bins=bin_features([x])[0] if all(math.isfinite(float(v)) for v in x) else [-1]*8
        ticks=bundle['target_ticks'].get(head)
        row=dict(selected_order=i,sample_id=identifier,**{k:sample[k] for k in (
            'signal_time','ticker','centre_id','label_end','y_exc','U')})
        row.update(target_ticks=decimal(ticks[i]) if ticks else None,
            weight=decimal(bundle['weights'][i]),age_bucket=bundle['age_buckets'][i],
            **{k:bundle[k] for k in ('fit_cutoff','group','year','model_id','fit_id','name')},head=head)
        row.update({'x'+str(j):v for j,v in enumerate(x)})
        row.update({'b'+str(j):v for j,v in enumerate(bins)})
        result.append(row)
    return result


def typed(frame):
    result=frame.copy()
    integers={'year','model_year','group','bar','signal_bar','entry_bar','exit_bar','campaign',
        'deadline_days','window_start','window_end','selected_order','age_bucket','stage','n','feature','boundary'}|{'b'+str(i) for i in range(8)}
    exact={'count','weight_sum','residual_sum','gain_numerator','gain_denominator','leaf',
           'target_ticks','weight','score_ticks','ticks','U_ticks'}
    for column in result:
        values=result[column]
        if column in exact:
            for value in values.dropna():
                parse_decimal(value)
            result[column]=pd.array(values,dtype='string')
        elif column in integers:
            present=values.dropna()
            if any(isinstance(v,bool) or int(v)!=v or not -(2**63)<=int(v)<2**63 for v in present):
                raise ValueError('invalid bounded integer evidence')
            result[column]=pd.array(values,dtype='Int64')
        elif len(values.dropna()) and values.dtype==object and all(isinstance(v,bool) for v in values.dropna()):
            result[column]=pd.array(values,dtype='boolean')
    return result
