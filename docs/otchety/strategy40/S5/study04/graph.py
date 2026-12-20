"""Audit exact order without identifying any two nearby binary64 values."""
from fractions import Fraction
from itertools import permutations
import math
import pandas as pd

from s504.schema import NAMES
from study04.source import HERE,ROLES,digest,checked_bytes,parse_entry,require
from study.measure import compare

AXES=('sh','annual','dd','days')


def exact(a,b):
    require(math.isfinite(a) and math.isfinite(b),'finite score')
    f=Fraction(float(b))-Fraction(float(a))
    sign=int(b>a)-int(b<a)
    require((f>0)-(f<0)==sign,'comparison discrepancy')
    return str(f),sign


def own(frame):
    require(tuple(frame.book)==NAMES,'book identity')
    rows=frame.set_index('book').to_dict('index')
    results={}
    for prefix,family in [('', 'day'),('E_', 'combined')]:
        names=[b for b in NAMES[1:] if b.startswith('E_')==bool(prefix)]
        higher={b:[] for b in names}
        for a,b in permutations(names,2):
            x,y=rows[a],rows[b]
            require(x['family']==y['family']==family,'wrong family')
            differences=[exact(x[k],y[k]) for k in AXES]
            signs=[v for _,v in differences]
            win=min(signs)>=0 and max(signs)>0
            if win:
                higher[a].append(b)
            results[a,b]=dict(edge=win,diff=[v for v,_ in differences],sign=signs)
        for k,rivals in higher.items():
            require(rows[k]['dominated']==len(rivals) and rows[k]['superior']==','.join(rivals),
                    'incorrect published list '+k)
    require(len(results)==288,'ordered pairs')
    return results,rows


def verify(outputs):
    (one,x),(two,y)=[own(outputs[r]['scores']) for r in ROLES]
    require(one.keys()==two.keys(),'graph inventory')
    for key in one:
        require(one[key]['sign']==two[key]['sign'] and one[key]['edge']==two[key]['edge'],
                'coordinate order '+repr(key))
    for k in NAMES:
        for col in x[k]:
            if col.startswith(('gate_','target_')) or col in ('dominated','superior','removed','trades'):
                a,b=x[k][col],y[k][col]
                require(a==b or (pd.isna(a) and pd.isna(b)),'score decision')
    return [dict(a=k[0],b=k[1],signs=one[k]['sign'],edge=one[k]['edge'],
                 author=one[k]['diff'],independent=two[k]['diff']) for k in one]
