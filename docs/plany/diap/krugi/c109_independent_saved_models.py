"""Saved-only chosen-tree/ridge arithmetic and cold-schedule checking; NEVER fit."""
from fractions import Fraction
import hashlib
import json
import math
import numbers
import struct
import numpy as np
import pandas as pd
from c109_independent_fit import round_even_ratio,bin_features
from c109_independent_training import selected_rows,_encoded,vintage_weights,model_identity
from c109_independent_tables import parse_decimal


def index_groups(frame,keys):
    if not set(keys).issubset(frame):
        raise ValueError('missing indexed evidence key')
    if not len(frame):
        return {}
    return {key:frame.iloc[ix].reset_index(drop=True)
            for key,ix in frame.groupby(keys[0] if len(keys)==1 else keys,dropna=False,sort=False).indices.items()}


def exact(value):
    if not isinstance(value,numbers.Integral) or isinstance(value,bool):
        raise ValueError('model JSON integer changed/coerced')
    return int(value)


def _leaf(node,row):
    while 'leaf' not in node:
        node=node['left' if row[node['feature']]<=node['boundary'] else 'right']
    return exact(node['leaf'])


def _node(node,ids,x,residual,w,depth,path,stage,trace):
    W=sum(w[i] for i in ids);S=sum(w[i]*residual[i] for i in ids)
    evidence=dict(stage=stage,path=path,count=len(ids),weight_sum=W,residual_sum=S,
        membership_sha256=hashlib.sha256(struct.pack('<'+'i'*len(ids),*ids)).hexdigest())
    trace.append(evidence)
    if set(node)=={'leaf'}:
        value=exact(node['leaf'])
        if value!=round_even_ratio(S,4*W):
            raise ValueError('saved quarter leaf corrupt')
        evidence['leaf']=value;return
    if set(node)!=set(('feature','boundary','left','right')) or depth>=2:
        raise ValueError('saved tree schema/depth corrupt')
    f,k=exact(node['feature']),exact(node['boundary'])
    if not 0<=f<8 or not 0<=k<7:
        raise ValueError('saved split outside fixed grid')
    left=[i for i in ids if x[i][f]<=k];right=[i for i in ids if x[i][f]>k]
    if min(len(left),len(right))<100:
        raise ValueError('actual-row minleaf violated')
    sl=sum(w[i]*residual[i] for i in left);wl=sum(w[i] for i in left)
    gain=Fraction(sl*sl,wl)+Fraction((S-sl)**2,W-wl)
    if not gain>Fraction(S*S,W):
        raise ValueError('saved split has no strict weighted gain')
    evidence.update(feature=f,boundary=k,gain_numerator=gain.numerator,gain_denominator=gain.denominator)
    _node(node['left'],left,x,residual,w,depth+1,path+'L',stage,trace)
    _node(node['right'],right,x,residual,w,depth+1,path+'R',stage,trace)


def verify_tree(model,x,y,w,flat):
    if (model.get('kind')!='weighted_tree' or exact(model['n'])!=len(y) or
            exact(model['stages'])!=32 or exact(model['min_leaf'])!=100 or len(model['trees'])!=32
            or exact(model['weight_sum'])!=sum(w)):
        raise ValueError('saved model architecture/weight sum corrupt')
    f0=round_even_ratio(sum(a*b for a,b in zip(w,y)),sum(w))
    if exact(model['f0'])!=f0:
        raise ValueError('weighted F0 corrupt')
    prediction=[f0]*len(y);expected=[]
    for stage,tree in enumerate(model['trees']):
        residual=[t-p for t,p in zip(y,prediction)]
        _node(tree,list(range(len(y))),x,residual,w,0,'',stage,expected)
        prediction=[p+_leaf(tree,row) for p,row in zip(prediction,x)]
    if [exact(v) for v in model['train_predictions']]!=prediction:
        raise ValueError('stored weighted training predictions corrupt')
    expected.sort(key=lambda r:(r['stage'],len(r['path']),r['path']))
    if len(model['trace'])!=len(expected) or len(flat)!=len(expected):
        raise ValueError('saved trace inventory missing/duplicated')
    flat_map={(int(r.stage),r.path):r._asdict() for r in flat.itertuples(index=False)}
    if len(flat_map)!=len(flat):
        raise ValueError('duplicate flattened node trace')
    for row,core in zip(expected,model['trace']):
        if any(core.get(k)!=v or (isinstance(v,int) and type(core.get(k)) is not int) for k,v in row.items()):
            raise ValueError('full model chosen-node arithmetic corrupt')
        actual=flat_map.get((row['stage'],row['path']))
        if actual is None:
            raise ValueError('flattened node omitted')
        for key in ('count','weight_sum','residual_sum','gain_numerator','gain_denominator','leaf'):
            if key in row and parse_decimal(actual[key])!=row[key]:
                raise ValueError('flattened arbitrary integer rounded/corrupt')
            if key not in row and pd.notna(actual.get(key)):
                raise ValueError('unexpected flattened node value')
        for key in ('membership_sha256','feature','boundary'):
            if key in row and actual[key]!=row[key]:
                raise ValueError('flattened node membership/split corrupt')


def verify_ridge(model,x,y,moment):
    vectors=[[1]+[2*b-7 for b in row] for row in x];n=len(y)
    matrix=[[sum(v[i]*v[j] for v in vectors)+(4*n if i==j and i else 0)
             for j in range(9)] for i in range(9)]
    rhs=[sum(v[j]*t for v,t in zip(vectors,y)) for j in range(9)]
    if model.get('kind')!='ridge' or exact(model['n'])!=n or exact(model['lam'])!=4:
        raise ValueError('ridge architecture/normalization corrupt')
    if [[exact(v) for v in row] for row in model['matrix']]!=matrix or [exact(v) for v in model['rhs']]!=rhs:
        raise ValueError('ridge fixed integer moments corrupt')
    beta=[]
    for pair in model['coefficients']:
        a,b=map(parse_decimal,pair)
        if b<=0 or math.gcd(a,b)!=1:
            raise ValueError('ridge noncanonical fraction')
        beta.append(Fraction(a,b))
    if len(beta)!=9 or any(sum(Fraction(v)*c for v,c in zip(row,beta))!=t for row,t in zip(matrix,rhs)):
        raise ValueError('ridge coefficients do not solve fixed λ4 normal equations')
    _ridge_trace(model,matrix,beta,vectors)
    for field,value in (('matrix_json',matrix),('rhs_json',rhs),('coefficients_json',model['coefficients'])):
        if json.loads(moment[field])!=value:
            raise ValueError('flattened ridge evidence corrupt')


def _fraction(pair):
    a,b=map(parse_decimal,pair)
    if b<=0 or math.gcd(a,b)!=1:
        raise ValueError('noncanonical stored solver rational')
    return Fraction(a,b)


def _ridge_trace(model,matrix,beta,vectors):
    if 'lower' in model or 'diagonal' in model:
        lower=[[_fraction(v) for v in row] for row in model['lower']]
        diagonal=[_fraction(v) for v in model['diagonal']]
        if len(lower)!=9 or any(len(row)!=9 for row in lower) or len(diagonal)!=9 or min(diagonal)<=0:
            raise ValueError('ridge LDL evidence dimensions/pivots corrupt')
        for i in range(9):
            for j in range(9):
                if (i==j and lower[i][j]!=1) or (i<j and lower[i][j]!=0):
                    raise ValueError('ridge lower triangle/unit diagonal corrupt')
                if sum(lower[i][k]*diagonal[k]*lower[j][k] for k in range(9))!=matrix[i][j]:
                    raise ValueError('ridge supplied LDL does not factor declared matrix')
    predictions=[round_even_ratio(v.numerator,v.denominator) for v in (
        sum((b*c for b,c in zip(beta,row)),Fraction()) for row in vectors)]
    if [exact(v) for v in model['train_predictions']]!=predictions:
        raise ValueError('stored ridge training predictions corrupt')


def _models(fit,model_rows):
    result={}
    for row in model_rows.to_dict('records'):
        if row['head'] in result:
            raise ValueError('duplicate model head')
        result[row['head']]=json.loads(row['model_json'])
    expected={'return','utility'} if fit['name'].endswith('-2') else {'return'}
    if set(result)!=expected:
        raise ValueError('missing paired model head')
    return result


def _selected(fit,papers,flat):
    rows=selected_rows(papers,fit['name'],fit['fit_cutoff'],fit['group'],fit['ablation'])
    if fit['reason']=='not_requested':
        rows=[]
    ids=[r['sample_id'] for r in rows]
    if len(ids)!=int(fit['n']):
        raise ValueError('fit selected raw count corrupt')
    encoded=_encoded(rows,fit['name'])
    valid=encoded is not None
    reason='valid' if valid and len(rows)>=1000 else 'cold_train' if valid else 'invalid_selected'
    if fit['reason']!='not_requested' and (fit['reason']!=reason or bool(fit['valid'])!=(reason=='valid')):
        raise ValueError('validation/support classification changed')
    for head in fit['models']:
        actual=flat.get((fit['model_id'],head),pd.DataFrame()).sort_values('selected_order') if (fit['model_id'],head) in flat else pd.DataFrame()
        if len(actual)!=len(ids) or (len(ids) and actual.sample_id.tolist()!=ids):
            raise ValueError('strict cutoff/group/same-ID selection corrupt')
        if len(ids) and [exact(v) for v in actual.selected_order]!=list(range(len(ids))):
            raise ValueError('selected row order corrupt')
        _raw_selected(actual,rows,encoded,head)
    fit.update(selected_ids=ids,label_ends=[r['label_end'] for r in rows])
    if not fit['valid']:
        if any(m is not None for m in fit['models'].values()):
            raise ValueError('invalid/cold bundle has a model')
        return rows,None,None
    return rows,encoded[0],encoded[1]


def _raw_selected(actual,rows,encoded,head):
    for saved,paper in zip(actual.to_dict('records'),rows):
        for field in ('signal_time','ticker','centre_id','label_end','y_exc','U'):
            a,b=saved[field],paper[field]
            if (pd.isna(a)!=pd.isna(b)) or (pd.notna(a) and a!=b):
                raise ValueError('selected original teacher/source field changed')
        xs=[paper['x'+str(i)] for i in range(8)]
        if not np.allclose([saved['x'+str(i)] for i in range(8)],xs,rtol=0,atol=0,equal_nan=True):
            raise ValueError('selected raw observed features changed')
        bins=bin_features([xs])[0] if all(math.isfinite(float(v)) for v in xs) else [-1]*8
        if [saved['b'+str(i)] for i in range(8)]!=bins:
            raise ValueError('selected raw bin encoding changed')
    if encoded is not None and len(rows):
        if [parse_decimal(v) for v in actual.target_ticks]!=encoded[1][head]:
            raise ValueError('selected target encoding changed')
    elif len(rows) and actual.target_ticks.notna().any():
        raise ValueError('invalid selected target coerced to usable ticks')


def verify_models(tables,name,years):
    fits=tables['model_fits'];selected=index_groups(tables['model_selected'],['model_id','head'])
    models=index_groups(tables['model_models'],['model_id']);trace=index_groups(tables['model_trace'],['model_id','head'])
    moments=index_groups(tables['ridge_moments'],['model_id']);schedule=[]
    if fits.model_id.duplicated().any():
        raise ValueError('duplicate immutable fit ID')
    if set(models)!=set(fits.model_id) or any(k[0] not in models for k in set(selected)|set(trace)):
        raise ValueError('model evidence has unknown/missing fit IDs')
    for row in fits.to_dict('records'):
        for field in ('year','n','parameter'):
            row[field]=exact(row[field])
        row['group']=None if pd.isna(row['group']) else exact(row['group'])
        row['fit_cutoff']=pd.Timestamp(row['fit_cutoff']);row['request_time']=pd.Timestamp(row['request_time'])
        if row['name']!=name or row['year']!=row['fit_cutoff'].year or int(row['year']) not in years:
            raise ValueError('model year/name outside declared policy')
        if row['model_id'] not in models:
            raise ValueError('missing full model JSON')
        row['models']=_models(row,models[row['model_id']]);rows,x,targets=_selected(row,tables['paper_campaigns'],selected)
        if row['valid']:
            w=vintage_weights(rows,row['fit_cutoff'],int(row['parameter'])) if name.endswith('-1') and not row['ablation'] else [1]*len(rows)
            _training_values(row,selected,rows,x,targets,w)
            for head,model in row['models'].items():
                if name.endswith('-3'):
                    evidence=moments.get(row['model_id'])
                    if evidence is None or len(evidence)!=1:
                        raise ValueError('ridge moments absent/duplicate')
                    verify_ridge(model,x,targets[head],evidence.iloc[0])
                else:
                    verify_tree(model,x,targets[head],w,trace.get((row['model_id'],head),pd.DataFrame()))
        if model_identity(row,name,int(row['parameter']),bool(row['ablation']))!=row['model_id']:
            raise ValueError('scientific immutable model ID corrupt')
        schedule.append(row)
    _schedule(schedule,years,name)
    expected_selected={(b['model_id'],h) for b in schedule if b['n'] for h in b['models']}
    expected_trace={(b['model_id'],h) for b in schedule if b['valid'] and not name.endswith('-3') for h in b['models']}
    expected_ridge={b['model_id'] for b in schedule if b['valid'] and name.endswith('-3')}
    if set(selected)!=expected_selected or set(trace)!=expected_trace or set(moments)!=expected_ridge:
        raise ValueError('head/trace/moment inventory missing or unexpected')
    return schedule


def _training_values(fit,groups,rows,x,targets,w):
    for head,y in targets.items():
        frame=groups[(fit['model_id'],head)].sort_values('selected_order')
        if [parse_decimal(v) for v in frame.target_ticks]!=y or [parse_decimal(v) for v in frame.weight]!=w:
            raise ValueError('selected target ticks/vintage weights corrupt')
        if frame[['b'+str(i) for i in range(8)]].to_numpy().tolist()!=x:
            raise ValueError('selected feature bins corrupt')
        expected=[[r['x'+str(i)] for i in range(8)] for r in rows]
        if not np.array_equal(frame[['x'+str(i) for i in range(8)]].to_numpy(float),np.asarray(expected,float)):
            raise ValueError('selected observed features changed')


def _schedule(schedule,years,name):
    for year in years:
        groups=(0,1,2) if name.endswith('-3') and not schedule[0]['ablation'] else (None,)
        for group in groups:
            rows=[r for r in schedule if r['year']==year and r['group']==group]
            jan=[r for r in rows if r['fit_cutoff']==pd.Timestamp(year,1,1)]
            july=[r for r in rows if r['fit_cutoff']==pd.Timestamp(year,7,1)]
            if len(jan)!=1 or len(july)>1 or len(rows)!=len(jan)+len(july):
                raise ValueError('strict Jan/July request inventory corrupt')
            if july and jan[0]['reason']!='cold_train':
                raise ValueError('noncold January received July rescue')
            if any(pd.notna(r['request_time']) and (r['request_time']<r['fit_cutoff'] or r['request_time'].year!=year) for r in rows):
                raise ValueError('request precedes logical cutoff/year')
