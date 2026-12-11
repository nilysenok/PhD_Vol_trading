"""Independent scalar/integer C108 fit; no author predictor/target imports."""
from fractions import Fraction
import math
import numbers
import hashlib
import struct

SIGNED=(-2.,-1.,-.5,0.,.5,1.,2.)
BASE=[SIGNED,SIGNED,SIGNED,(0.,.25,.5,1.,2.,4.,8.),
      (-.75,-.5,-.25,0.,.25,.5,.75),SIGNED,SIGNED,SIGNED]
EDGES=dict(M1=BASE+[(0.,.005,.01,.02,.04,.08,.16),(0.,.0125,.025,.05,.1,.2,.4)],
           N=BASE,D=BASE,FRESH=BASE,CONT=BASE+[(0.,.25,.5,1.,1.5,2.,2.5)]*2+
           [(0.,.25,.5,1.,2.,3.,4.),(0.,.125,.25,.5,1.,2.,4.)])


def even(n,d):
    if type(n) is not int or type(d) is not int or d<=0:
        raise ValueError('integer rational required')
    sign=-1 if n<0 else 1
    whole,rem=divmod(abs(n),d)
    return sign*(whole+int(2*rem>d or (2*rem==d and whole%2)))


def ticks(value,head):
    value=float(value)
    scaled=value/(1e-6 if head=='D' else 1e-8)
    if not math.isfinite(value) or not math.isfinite(scaled):
        raise ValueError('nonfinite target/overflow')
    return round(scaled)


def bins(matrix,head):
    result=[]
    for row in matrix:
        if len(row)!=len(EDGES[head]) or not all(math.isfinite(float(x)) for x in row):
            raise ValueError('nonfinite/mismatched defined features')
        result.append([sum(e<float(v) for e in edges) for v,edges in zip(row,EDGES[head])])
    return result


def leaf(node,row):
    while 'leaf' not in node:
        node=node['left'] if row[node['feature']]<=node['boundary'] else node['right']
    return node['leaf']


def predict(model,matrix):
    return [model['f0']+sum(leaf(t,row) for t in model['trees']) for row in matrix]


def split(matrix,residual,indices,minimum,histogram):
    n=len(indices);total=sum(residual[i] for i in indices)
    best=Fraction(total*total,n);chosen=None
    for f in range(len(matrix[0])):
        counts,sums=[0]*8,[0]*8
        if histogram:
            for i in indices:
                counts[matrix[i][f]]+=1;sums[matrix[i][f]]+=residual[i]
        left_n=left_sum=0
        for k in range(7):
            if histogram:
                left_n+=counts[k];left_sum+=sums[k]
            else:
                selected=[i for i in indices if matrix[i][f]<=k]
                left_n=len(selected);left_sum=sum(residual[i] for i in selected)
            right_n=n-left_n
            if min(left_n,right_n)<minimum:
                continue
            right_sum=total-left_sum
            gain=Fraction(left_sum**2,left_n)+Fraction(right_sum**2,right_n)
            if gain>best:
                best,chosen=gain,(f,k)
    return chosen,best


def fit(matrix,targets,*,histogram=False):
    matrix=[list(row) for row in matrix];targets=list(targets)
    if len(targets)!=len(matrix) or not targets:
        raise ValueError('empty/mismatched fit')
    if any(not isinstance(y,numbers.Integral) or isinstance(y,bool) for y in targets):
        raise ValueError('targets must be exact integer ticks')
    width=len(matrix[0])
    if width not in (8,10,12) or any(len(row)!=width or any(type(v) is not int or not 0<=v<=7 for v in row) for row in matrix):
        raise ValueError('invalid bins')
    targets=[int(y) for y in targets];initial=even(sum(targets),len(targets))
    model=dict(f0=initial,n=len(targets),stages=32,min_leaf=100,trees=[],trace=[])
    fitted=[initial]*len(targets)
    for stage in range(32):
        residual=[y-f for y,f in zip(targets,fitted)]
        tree=grow(matrix,residual,list(range(len(targets))),0,'',stage,model['trace'],histogram)
        model['trees'].append(tree)
        fitted=[f+leaf(tree,row) for f,row in zip(fitted,matrix)]
    model['trace'].sort(key=lambda r:(r['stage'],len(r['path']),r['path']))
    return model


def grow(matrix,residual,indices,depth,path,stage,trace,histogram):
    n=len(indices);total=sum(residual[i] for i in indices)
    chosen,gain=split(matrix,residual,indices,100,histogram) if depth<2 else (None,None)
    evidence=dict(stage=stage,path=path,count=n,sum=total,residual_sum=total,
        membership_sha256=hashlib.sha256(struct.pack('<'+'i'*n,*indices)).hexdigest())
    trace.append(evidence)
    if chosen is None:
        value=even(total,4*n);evidence['leaf']=value
        return dict(leaf=value)
    f,k=chosen;evidence.update(feature=f,boundary=k,gain_numerator=gain.numerator,gain_denominator=gain.denominator)
    left=[i for i in indices if matrix[i][f]<=k];right=[i for i in indices if matrix[i][f]>k]
    return dict(feature=f,boundary=k,
        left=grow(matrix,residual,left,depth+1,path+'L',stage,trace,histogram),
        right=grow(matrix,residual,right,depth+1,path+'R',stage,trace,histogram))


def action(head,forecast,*,a=None,duration=None,rate=None,margin=150000):
    if head=='M1':
        if not math.isfinite(a) or a<=0:
            raise ValueError('positive known signal scale required')
        p,q=float(a).as_integer_ratio()
        return int(forecast)*p>int(margin)*q
    if head=='N':
        if rate is None or not math.isfinite(float(rate)):
            return False
        bps=round(float(10000*float(rate)))
        return 36500*int(forecast)-bps*max(0,int(duration))>36500*int(margin)
    if head=='CONT':
        return int(forecast)<=0
    return int(forecast)>int(margin)
