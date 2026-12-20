"""Audit exact order without identifying any two nearby binary64 values."""
from fractions import Fraction
from itertools import permutations
import math
import pandas as pd

from s503.schema import NAMES
from study03.source import HERE,ROLES,digest,checked_bytes,parse_entry,require
from study.measure import compare

ACT=HERE/'audit03/front01.jsonl'
PIN='8b7e363bea5668a008c544fc02d3d59f2e9ece102d1220124ff01d73f15586ed'
AXES=('sh','annual','dd','days')
EDGES={('AR','CP'),('A','CP'),('BR','CP'),('B','CP'),('E_AR','E_A')}


def disagreement():
    raw=checked_bytes(ACT)
    require(digest(raw)==PIN,'diagnostic binding')
    start,end=map(parse_entry,raw.splitlines())
    require(start['event']=='START' and end['event']=='SUCCESS' and start['calls']==end['calls']==0,
            'diagnostic state')
    return end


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
    require(len(results)==242,'ordered pairs')
    return results,rows


def verify(mode,scores,pins):
    require(mode in ('cash','positive','R','matrix') and len(scores)==2,'scope')
    unusual=mode=='matrix'
    expected={}
    if unusual:
        act=disagreement()
        require(pins==act['pins'],'matrix scores SHA')
        expected={(q['target'],q['other']):q['values'] for q in act['pairs']}
        require(len(act['pairs'])==5 and set(expected)==EDGES,'diagnostic set')
    (graph,x),(peer,y)=map(own,scores)
    conflicts=set()
    report=[]
    for key,v in graph.items():
        w=peer[key]
        a,b=key
        if v['edge']!=w['edge']:
            require(key in expected and w['edge'] and not v['edge'],'unexpected dominance')
            conflicts.add(key)
            for i,side in enumerate((x,y)):
                for col in AXES:
                    require([side[a][col],side[b][col]]==expected[key][i][col],'metric drift')
            power=47 if a=='E_AR' else 52
            require(v['diff'][1]==str(Fraction(-1,1<<power)) and w['diff'][1]=='0' and
                    v['sign']==[1,-1,int(a!='E_AR'),0] and w['sign']==[1,0,int(a!='E_AR'),0],
                    'unexpected annual gap')
        report.append(dict(target=a,other=b,author=v,independent=w,unanimous=v['edge'] and w['edge'],
                           status='FRONT_DISAGREEMENT' if key in conflicts else 'AGREE'))
    require(conflicts==set(expected),'missing disagreement')
    numeric={}
    for name in NAMES:
        numeric[name]={}
        for k,l in x[name].items():
            r=y[name][k]
            if pd.isna(l) or pd.isna(r):
                require(pd.isna(l) and pd.isna(r),'missing field')
            elif isinstance(l,str):
                require(l==r or unusual and k=='superior','text field')
            else:
                numeric[name][k]=exact(l,r)
                if k.startswith(('target_','gate_')) or k in ('trades','removed'):
                    require(l==r,'decision')
    return dict(status='FRONT_DISAGREEMENT' if unusual else 'AGREE',
                count=len(conflicts),pairs=report,fields=numeric)


def review(mode,outputs,pins):
    frames=[q['scores'] for q in outputs]
    graph=verify(mode,frames,pins)
    if mode=='matrix':
        # The two lists have already been checked exactly against all original paired decisions.
        outputs=[dict(q,scores=q['scores'].drop(columns=['dominated','superior'])) for q in outputs]
    return compare(*outputs),graph
