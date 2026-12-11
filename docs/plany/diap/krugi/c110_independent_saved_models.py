"""Own saved witness validator. No tree search, training, predictor or policy calls."""
import hashlib
import json
import math
import numbers
from fractions import Fraction
import numpy as np
import pandas as pd
from c110_independent_persist import canonical,exact_integer


def fail(ok,message):
    if not ok:raise ValueError(message)


def strict_json(value):
    def pairs(items):
        result={}
        for key,item in items:
            fail(key not in result,'duplicate JSON field');result[key]=item
        return result
    return json.loads(value,object_pairs_hook=pairs)


def ints(value):
    if isinstance(value,dict):
        for item in value.values():ints(item)
    elif isinstance(value,list):
        for item in value:ints(item)
    else:fail(not isinstance(value,(bool,float)),'lossless integer core required')


def even(n,d):
    fail(type(n) is int and type(d) is int and d>0,'integer arithmetic domain')
    q,r=divmod(abs(n),d);q+=2*r>d or (2*r==d and q%2)
    return -q if n<0 else q


def witness(node,rows,bins,residual,stage,path,trace,updates):
    count=len(rows);total=sum(residual[i] for i in rows)
    fail(count>0,'empty persisted node')
    item=dict(stage=stage,path=path,count=count,residual_sum=total,
        membership_sha256=hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest())
    if set(node)=={'leaf'}:
        fail(type(node['leaf']) is int and node['leaf']==even(total,4*count),'persisted quarter leaf mismatch')
        trace.append(dict(item,leaf=node['leaf']));updates.extend((i,node['leaf']) for i in rows)
        return
    fail(set(node)=={'feature','boundary','left','right'} and len(path)<2,'tree depth/schema mismatch')
    f,k=node['feature'],node['boundary'];fail(type(f) is int and type(k) is int and 0<=f<4 and 0<=k<7,'public X4 split domain')
    left=[i for i in rows if bins[i][f]<=k];right=[i for i in rows if bins[i][f]>k]
    fail(min(len(left),len(right))>=100,'minleaf100 violated')
    gain=Fraction(sum(residual[i] for i in left)**2,len(left))+Fraction(sum(residual[i] for i in right)**2,len(right))
    fail(gain>Fraction(total*total,count),'nonpositive split improvement')
    trace.append(dict(item,feature=f,boundary=k,gain_numerator=gain.numerator,gain_denominator=gain.denominator))
    witness(node['left'],left,bins,residual,stage,path+'L',trace,updates)
    witness(node['right'],right,bins,residual,stage,path+'R',trace,updates)


def head(model,targets,bins):
    ints(model);fail(set(model)=={'f0','trees','trace','n','stages','min_leaf','train_predictions'},'public head schema')
    fail(model['n']==len(targets) and model['stages']==32 and model['min_leaf']==100,'fixed head constants')
    fail(len(model['trees'])==32 and model['f0']==even(sum(targets),len(targets)),'head baseline/stages')
    predictions=[model['f0']]*len(targets);all_trace=[]
    for stage,tree in enumerate(model['trees']):
        residual=[t-p for t,p in zip(targets,predictions)];trace=[];updates=[]
        witness(tree,list(range(len(targets))),bins,residual,stage,'',trace,updates)
        fail(len(updates)==len(targets) and len({i for i,_ in updates})==len(targets),'tree membership coverage')
        all_trace.extend(sorted(trace,key=lambda row:(len(row['path']),row['path'])))
        for i,leaf in updates:predictions[i]+=leaf
    fail(all_trace==model['trace'] and predictions==model['train_predictions'],'saved exact residual/gain/membership mismatch')


def shrink(model,selected,targets):
    ints(model);strength=100;n=len(targets);prior=Fraction(sum(targets),n)
    fail(set(model)=={'n','strength','global_prior','cell_prior','theta','cells','paper_cells'},'own shrink schema')
    fail(model['n']==n and model['strength']==strength and model['global_prior']==[prior.numerator,prior.denominator],'global shrink moments')
    cells={};members={}
    for row,target in zip(selected.to_dict('records'),targets):
        cell=(int(row['x1']>=4),int(row['x0']>=.5));key=(row['ticker'],)+cell
        for table,identity in ((cells,cell),(members,key)):
            item=table.setdefault(identity,[0,0]);item[0]+=1;item[1]+=target
    fail(model['cells']=={','.join(map(str,k)):v for k,v in cells.items()},'cell shrink moments')
    fail(model['paper_cells']=={'|'.join(map(str,k)):v for k,v in members.items()},'ticker shrink moments')
    means={}
    for a in range(2):
        for b in range(2):
            count,total=cells.get((a,b),(0,0));m=(total+strength*prior)/(count+strength);means[(a,b)]=m
    pack=lambda value:[value.numerator,value.denominator]
    fail(model['cell_prior']=={','.join(map(str,k)):pack(v) for k,v in means.items()},'nested cell prior')
    expected={'|'.join(map(str,k)):pack((s+strength*means[k[1:]])/(c+strength)) for k,(c,s) in members.items()}
    fail(model['theta']==expected,'nested ticker shrink rational')


def verify(tables,name):
    models=tables['model_states'];samples=tables.get('samples',pd.DataFrame());fail(not models.year.duplicated().any(),'duplicate snapshot year')
    snapshots={}
    for record in models.itertuples(index=False):
        fail(all(isinstance(v,numbers.Integral) and not isinstance(v,(bool,np.bool_)) for v in (record.year,record.n)),'snapshot year/support must be lossless integers')
        year=int(record.year);cutoff=pd.Timestamp(year,1,1)
        selected=samples[(samples.strategy==name[:2])&(samples.status=='closed')&(pd.to_datetime(samples.label_end)<cutoff)&(pd.to_datetime(samples.signal_time)>=pd.Timestamp('2014-01-01'))].sort_values(['signal_time','ticker','sample_id'],kind='stable')
        ids=selected.sample_id.tolist();fail(pd.Timestamp(record.cutoff)==cutoff and strict_json(record.selected_ids)==ids and int(record.n)==len(ids),'strict annual selected IDs/support')
        targets=[round(float(y)/1e-8) for y in selected.y_exc]
        fail(all(math.isfinite(float(y)) for y in selected.y_exc),'corrupt selected Y')
        utilities=[exact_integer(u)*1000000 for u in selected.utility]
        snapshot=strict_json(record.snapshot_json);model=strict_json(record.model_json)
        digest=snapshot.pop('model_id');fail(digest==record.model_id and hashlib.sha256(canonical(snapshot).encode()).hexdigest()==digest,'snapshot identity mismatch')
        fail(snapshot['model']==model and snapshot['selected_ids']==ids and snapshot['n']==len(ids),'snapshot payload mismatch')
        cold=len(ids)<1000;fail(record.status==('COLD_TRAIN' if cold else 'VALID'),'cold support semantics')
        if cold:fail(model is None,'cold fallback hid invalid fitted core')
        elif name.endswith('1'):
            bins=[[int(row[f'b{j}']) for j in range(4)] for row in selected.to_dict('records')]
            head(model['Y'],targets,bins);head(model['U'],utilities,bins)
        else:shrink(model,selected,targets)
        snapshots[year]=dict(snapshot,model_id=digest)
    return snapshots
