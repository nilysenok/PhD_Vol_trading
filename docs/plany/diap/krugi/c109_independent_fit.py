"""Own C109 weighted rational tree oracle; no author/sklearn model calls."""
from fractions import Fraction
import hashlib
import numbers
import struct
from c107_independent_fit import bin_features, target_ticks, round_even_ratio


def _integers(values, positive=False):
    answer=[]
    for v in values:
        if not isinstance(v,numbers.Integral) or isinstance(v,bool):
            raise TypeError('exact integer required')
        if positive and v<=0:
            raise ValueError('positive weights required')
        answer.append(int(v))
    return answer


def _matrix(rows):
    result=[]
    for row in rows:
        x=_integers(row)
        if len(x)!=8 or any(b<0 or b>7 for b in x):
            raise ValueError('eight bins in0..7 required')
        result.append(x)
    return result


def _value(node,row):
    while 'leaf' not in node:
        node=node['left' if row[node['feature']]<=node['boundary'] else 'right']
    return node['leaf']


def predict_integer(model,X_bins):
    return [model['f0']+sum(_value(t,row) for t in model['trees'])
            for row in _matrix(X_bins)]


def _split_scalar(x,r,w,ids,minimum):
    W=sum(w[i] for i in ids);S=sum(w[i]*r[i] for i in ids)
    best=Fraction(S*S,W);selected=None
    for feature in range(8):
        for boundary in range(7):
            left=[i for i in ids if x[i][feature]<=boundary]
            right=[i for i in ids if x[i][feature]>boundary]
            if min(len(left),len(right))<minimum:
                continue
            wl=sum(w[i] for i in left);sl=sum(w[i]*r[i] for i in left)
            wr=W-wl;sr=S-sl
            gain=Fraction(sl*sl,wl)+Fraction(sr*sr,wr)
            if gain>best:
                best=gain;selected=(feature,boundary,left,right)
    return best,selected


def _split_histogram(x,r,w,ids,minimum):
    W=sum(w[i] for i in ids);S=sum(w[i]*r[i] for i in ids)
    best=Fraction(S*S,W);selected=None
    for f in range(8):
        counts=[0]*8;weights=[0]*8;sums=[0]*8
        for i in ids:
            b=x[i][f];counts[b]+=1;weights[b]+=w[i];sums[b]+=w[i]*r[i]
        n=wl=sl=0
        for k in range(7):
            n+=counts[k];wl+=weights[k];sl+=sums[k]
            if min(n,len(ids)-n)<minimum:
                continue
            gain=Fraction(sl*sl,wl)+Fraction((S-sl)**2,W-wl)
            if gain>best:
                best=gain;selected=(f,k)
    if selected is None:
        return best,None
    f,k=selected
    return best,(f,k,[i for i in ids if x[i][f]<=k],
                 [i for i in ids if x[i][f]>k])


def _grow(x,r,w,ids,depth,path,stage,minimum,trace,histogram):
    count=len(ids);W=sum(w[i] for i in ids);S=sum(w[i]*r[i] for i in ids)
    evidence=dict(stage=stage,path=path,count=count,weight_sum=W,
        residual_sum=S,membership_sha256=hashlib.sha256(
        struct.pack('<'+'i'*count,*ids)).hexdigest())
    trace.append(evidence)
    best,choice=(Fraction(S*S,W),None)
    if depth<2:
        method=_split_histogram if histogram else _split_scalar
        best,choice=method(x,r,w,ids,minimum)
    if choice is None:
        leaf=round_even_ratio(S,4*W);evidence['leaf']=leaf
        return dict(leaf=leaf)
    f,k,left,right=choice
    evidence.update(feature=f,boundary=k,gain_numerator=best.numerator,
                    gain_denominator=best.denominator)
    return dict(feature=f,boundary=k,
        left=_grow(x,r,w,left,depth+1,path+'L',stage,minimum,trace,histogram),
        right=_grow(x,r,w,right,depth+1,path+'R',stage,minimum,trace,histogram))


def _fit(X_bins,target_ticks,weights,stages,min_leaf,histogram):
    x=_matrix(X_bins);y=_integers(target_ticks)
    w=[1]*len(y) if weights is None else _integers(weights,True)
    if not y or len(x)!=len(y) or len(w)!=len(y):
        raise ValueError('nonempty aligned matrix/targets/weights required')
    stages,min_leaf=_integers([stages,min_leaf],True)
    W=sum(w);f0=round_even_ratio(sum(a*b for a,b in zip(w,y)),W)
    model=dict(f0=f0,trees=[],n=len(y),stages=stages,min_leaf=min_leaf,
               kind='weighted_tree',weight_sum=W,trace=[])
    fitted=[f0]*len(y)
    for stage in range(stages):
        r=[v-p for v,p in zip(y,fitted)]
        tree=_grow(x,r,w,list(range(len(y))),0,'',stage,min_leaf,model['trace'],histogram)
        model['trees'].append(tree)
        fitted=[p+_value(tree,row) for p,row in zip(fitted,x)]
    model['trace'].sort(key=lambda row:(row['stage'],len(row['path']),row['path']))
    model['train_predictions']=fitted
    return model


def fit_integer(X_bins,target_ticks,*,weights=None,stages=32,min_leaf=100):
    return _fit(X_bins,target_ticks,weights,stages,min_leaf,False)


def fit_histogram(X_bins,target_ticks,*,weights=None,stages=32,min_leaf=100):
    return _fit(X_bins,target_ticks,weights,stages,min_leaf,True)
