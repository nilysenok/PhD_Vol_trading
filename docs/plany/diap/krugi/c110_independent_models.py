"""Own C110 pooled dual-head/partial-pooling snapshots; fake/data supplied only."""
from fractions import Fraction
import hashlib
import json
import math
import numbers
import pandas as pd
from c110_independent_source import bins


def require(ok,message):
    if not ok:raise ValueError(message)


def vector(value):
    return json.loads(value) if isinstance(value,str) else list(value)


def integer(value):
    if isinstance(value,str):
        parsed=int(value)
        require(str(parsed)==value,'noncanonical integer string')
        return parsed
    require(isinstance(value,numbers.Integral) and not isinstance(value,bool),'exact integer required')
    return int(value)


def ticks(value):
    value=float(value);require(math.isfinite(value),'defined nonfinite Y')
    scaled=value/1e-8;require(math.isfinite(scaled),'Y tick overflow')
    return round(scaled)


def selected(papers,cutoff,strategy,utility=False):
    cutoff=pd.Timestamp(cutoff);rows=[]
    records=papers.to_dict('records') if hasattr(papers,'to_dict') else papers
    for p in records:
        if p.get('strategy',str(p['source_id']).split('|')[1])!=strategy:continue
        end=p.get('label_end')
        if pd.isna(end) or not pd.Timestamp(end)<cutoff:continue
        if pd.Timestamp(p['signal_time'])<pd.Timestamp('2014-01-01'):continue
        if p.get('status','closed')!='closed':continue
        if not p.get('executed',True) or not p.get('defined',True):continue
        x=vector(p['X4']);encoded=bins(x);target=ticks(p['Y'])
        if 'bins4' in p:require(vector(p['bins4'])==encoded,'inconsistent defined bins')
        row=dict(p,X4=x,bins4=encoded,target=target)
        if 'U' in p:integer(p['U']) # Whole teacher field validity, not a shrink predictor.
        if utility:
            row['utility_target']=integer(p['U'])*1000000
        rows.append(row)
    rows.sort(key=lambda p:(pd.Timestamp(p['signal_time']),p['ticker'],p['source_id']))
    require(len({p['source_id'] for p in rows})==len(rows),'duplicated paper rows')
    return rows


def tree_fit(rows,key):
    # Frozen OWN107 solver only. Extra constant dimensions can never form a legal split.
    from c107_independent_fit import fit_histogram
    matrix=[row['bins4']+[0,0,0,0] for row in rows]
    model=fit_histogram(matrix,[row[key] for row in rows],stages=32,min_leaf=100)
    require(all(t.get('feature',0)<4 for t in model['trace']),'constant dimension split')
    require(len(model['trees'])==32 and model['min_leaf']==100,'architecture changed')
    return model


def shrink_fit(rows,strength):
    require(strength in (50,100,200),'undeclared shrinkage')
    n=len(rows);require(n>=1000,'minimum1000 not satisfied')
    m0=Fraction(sum(p['target'] for p in rows),n);cells={};paper_cells={}
    for p in rows:
        cell=(int(p['X4'][1]>=4),int(p['X4'][0]>=.5));key=(p['ticker'],)+cell
        c=cells.setdefault(cell,[0,0]);c[0]+=1;c[1]+=p['target']
        c=paper_cells.setdefault(key,[0,0]);c[0]+=1;c[1]+=p['target']
    cell_prior={}
    for a in range(2):
        for b in range(2):
            nc,sc=cells.get((a,b),(0,0));cell_prior[(a,b)]=(sc+strength*m0)/(nc+strength)
    theta={}
    for key,(nic,sic) in paper_cells.items():theta[key]=(sic+strength*cell_prior[key[1:]])/(nic+strength)
    pack=lambda f:[f.numerator,f.denominator]
    return dict(n=n,strength=strength,global_prior=pack(m0),
        cell_prior={','.join(map(str,k)):pack(v) for k,v in cell_prior.items()},
        theta={'|'.join(map(str,k)):pack(v) for k,v in theta.items()},
        cells={','.join(map(str,k)):v for k,v in cells.items()},
        paper_cells={'|'.join(map(str,k)):v for k,v in paper_cells.items()})


def fit_one(papers,centre,cutoff,parameter=None):
    require(centre in ('S5-1','S6-1','S5-2','S6-2'),'unknown learned centre')
    kind=1 if centre.endswith('1') else 2
    rows=selected(papers,cutoff,centre[:2],utility=kind==1)
    result=dict(centre=centre,cutoff=pd.Timestamp(cutoff).isoformat(),n=len(rows),
        selected_ids=[p['source_id'] for p in rows],
        label_ends=[pd.Timestamp(p['label_end']).isoformat() for p in rows],
        status='COLD_TRAIN' if len(rows)<1000 else 'VALID',kind=kind,model=None,
        fit_requests=2 if kind==1 else 1,trained_models=0)
    if len(rows)>=1000:
        if kind==1:
            from c110_independent_public import public_tree,computational_sha
            raw_y=tree_fit(rows,'target');raw_u=tree_fit(rows,'utility_target')
            result['model']=dict(Y=public_tree(raw_y,rows),U=public_tree(raw_u,rows))
            result['engineering']=dict(solver='immutable OWN107 with four constant padding dimensions',
                computational_Y_sha256=computational_sha(raw_y),computational_U_sha256=computational_sha(raw_u),
                histogram_overhead_upper_vs_card=2,public_features=4)
        else:result['model']=shrink_fit(rows,100 if parameter is None else parameter)
        result['trained_models']=2 if kind==1 else 1
    payload=json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)
    result['model_id']=hashlib.sha256(payload.encode()).hexdigest()
    return result


def fit_years(papers,centre,years=None,parameter=None,calendar=None):
    records=papers.to_dict('records') if hasattr(papers,'to_dict') else list(papers)
    if years is None:
        observed=calendar if calendar is not None else [p['signal_time'] for p in records]
        years=sorted({pd.Timestamp(t).year for t in observed if pd.Timestamp(t).year>=2015})
    years=[integer(y) for y in years]
    require(len(set(years))==len(years) and all(y>=2015 for y in years),'unique years>=2015 required')
    return {y:fit_one(records,centre,pd.Timestamp(year=y,month=1,day=1),parameter) for y in years}


def predict(snapshot,event,parameter=None):
    if not event.get('feature_ready',True):return dict(mode='NO_FEATURE',accepted=False,model_id=snapshot['model_id'])
    x=vector(event['X4']);encoded=bins(x)
    if snapshot['status']=='COLD_TRAIN':
        require(snapshot['n']<1000 and snapshot['model'] is None,'invalid cold state')
        return dict(mode='COLD_B0',accepted=True,model_id=snapshot['model_id'])
    require(snapshot['status']=='VALID' and snapshot['n']>=1000,'invalid fit cannot become cold')
    if snapshot['kind']==1:
        from c107_independent_fit import predict_integer
        fy=predict_integer(snapshot['model']['Y'],[encoded+[0,0,0,0]])[0]
        fu=predict_integer(snapshot['model']['U'],[encoded+[0,0,0,0]])[0]
        theta=0 if parameter is None else parameter
        require(theta in (-.25,0,.25),'undeclared utility threshold')
        threshold=int(theta*1000000)
        return dict(mode='VALID_PAIR',accepted=fy>150000 and fu>threshold,FY=fy,FU=fu,model_id=snapshot['model_id'])
    model=snapshot['model'];cell=','.join(map(str,(int(x[1]>=4),int(x[0]>=.5))))
    key=event['ticker']+'|'+cell.replace(',','|')
    numerator,denominator=map(integer,model['theta'].get(key,model['cell_prior'][cell]))
    require(denominator>0,'nonpositive rational denominator')
    return dict(mode='VALID_SHRINK',accepted=numerator>150000*denominator,
        numerator=numerator,denominator=denominator,model_id=snapshot['model_id'])
