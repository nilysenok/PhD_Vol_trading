"""Separate width-four scalar exact fit oracle for the OWN107 padding adapter."""
from fractions import Fraction
import hashlib
import numbers
import struct
from c107_independent_fit import round_even_ratio


def prediction(node,row):
    while 'leaf' not in node:node=node['left'] if row[node['feature']]<=node['boundary'] else node['right']
    return node['leaf']


def split(matrix,residual,indices):
    count=len(indices);total=sum(residual[i] for i in indices)
    best=Fraction(total*total,count);selected=None
    for feature in range(4):
        for boundary in range(7):
            left=[];right=[]
            for i in indices:(left if matrix[i][feature]<=boundary else right).append(i)
            if min(len(left),len(right))<100:continue
            sl=sum(residual[i] for i in left);sr=sum(residual[i] for i in right)
            gain=Fraction(sl*sl,len(left))+Fraction(sr*sr,len(right))
            if gain>best:best=gain;selected=(feature,boundary,left,right)
    return best,selected


def fit_scalar_four(matrix,targets):
    if len(matrix)!=len(targets) or len(targets)<1000:raise ValueError('scalar minimum1000')
    if any(len(row)!=4 or any(not isinstance(x,numbers.Integral) or isinstance(x,bool) or not 0<=x<8 for x in row) for row in matrix):raise ValueError('exact X4 bins required')
    if any(not isinstance(x,numbers.Integral) or isinstance(x,bool) for x in targets):raise ValueError('exact targets')
    targets=list(map(int,targets));f0=round_even_ratio(sum(targets),len(targets))
    model=dict(f0=f0,trees=[],n=len(targets),stages=32,min_leaf=100,trace=[]);fitted=[f0]*len(targets)
    for stage in range(32):
        residual=[y-f for y,f in zip(targets,fitted)]
        def grow(indices,depth,path):
            n=len(indices);s=sum(residual[i] for i in indices)
            value,chosen=split(matrix,residual,indices) if depth<2 else (None,None)
            evidence=dict(stage=stage,path=path,count=n,sum=s,residual_sum=s,
                membership_sha256=hashlib.sha256(struct.pack('<'+'i'*n,*indices)).hexdigest())
            model['trace'].append(evidence)
            if chosen is None:
                leaf=round_even_ratio(s,4*n);evidence['leaf']=leaf
                return dict(leaf=leaf)
            feature,boundary,left,right=chosen
            evidence.update(feature=feature,boundary=boundary,gain_numerator=value.numerator,gain_denominator=value.denominator)
            return dict(feature=feature,boundary=boundary,left=grow(left,depth+1,path+'L'),right=grow(right,depth+1,path+'R'))
        tree=grow(list(range(len(targets))),0,'');model['trees'].append(tree)
        fitted=[f+prediction(tree,row) for f,row in zip(fitted,matrix)]
    model['trace'].sort(key=lambda row:(row['stage'],len(row['path']),row['path']))
    return model
