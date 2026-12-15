from exact import F,Expr,atom,join,best
from math import fsum
from functools import lru_cache
import pandas as pd
NAMES="AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()
L=(5,22,63)
BAD=pd.Timestamp('2015-01-20')
B=[f'B{l:02d}' for l in range(1,17)]
I=[f'I{l:02d}' for l in range(1,17)]
ACTIONS=['E5','E22','E63','U','A','I','C']+B+I
CONTRAST=['A/U','A/Bbar','I/Ibar','C/R','C/A','C/U']

def experts(past,ticker):
    e={};back={}
    for m in L:
        part=past[-m:]
        vals=[x for d,x in part if ticker!='IRAO' or d!=BAD]
        if len(vals)==m and fsum(vals)>0:
            e[m]=fsum(vals)/m;back[m]=0
        else:
            allpast=[x for d,x in past if ticker!='IRAO' or d!=BAD]
            e[m]=fsum(allpast)/len(allpast) if fsum(allpast)>0 else 1e-4
            back[m]=1 if fsum(allpast)>0 else 2
    return e,back

def history(source):
    book={}
    for t,rv in source.items():
        past=[]
        for d in sorted(rv):
            book[t,d]=experts(past,t)
            past.append((d,rv[d]))
    return book

def pairs(source,cut,validation=False):
    for ticker,rv in source.items():
        dates=sorted(d for d in rv if d<cut)
        for t,v in zip(dates,dates[22:]):
            if not validation and (t.to_period("Q")!=v.to_period("Q") or (ticker=="IRAO" and v==BAD)):continue
            yield ticker,t,v,rv[v]

def estimate(observations):
    # Rows (Y, E5, E22, E63), use rational products, compute two centered regressors.
    data=[tuple(map(F,a)) for a in observations]
    n=len(data)
    assert n
    avg=lambda vals:sum(vals,F(0))/n
    R=avg(y/e for y,a,e,d in data)
    Y=avg(x[0] for x in data)
    parts=[]
    for i in range(1,4):
        b=avg(x[2]/x[i]-1 for x in data)
        c=avg(1/x[i]-1/x[2] for x in data)
        diff=avg(x[0]*(1/x[i]-1/x[2]) for x in data)
        K=diff-R*b
        J=diff-Y*c
        G=Expr((0,x[i]/x[2],F(1,n)) for x in data)
        assert K-J==Y*c-R*b
        parts.append((G+atom(R*b),K,J))
    return parts

def pool(blocks):
    return [(join(x[0] for x in rows).scale(F(1,len(rows))),sum((x[1] for x in rows),F(0))/len(rows)) for rows in zip(*blocks)]

def frozen(names,Q,stats):
    sel={}; split={}
    if len(Q)<2:
        for i in names:
            sel[i]={name:22 for name in ACTIONS+['odd','even']}
    else:
        for i in names:
            a=[stats[i,q] for q in Q]
            split[i]=dict(all=pool(a),odd=pool(a[::2]),even=pool(a[1::2]))
        for idx,i in enumerate(names):
            u=[x[0] for x in split[i]['all']]
            def selk(d,z='all',use=True):
                return best([atom(k)+(v if use else Expr()) for v,(_,k) in zip(u,split[d][z])])
            action=dict(U=best(u),A=selk(i),I=selk(i,use=False),odd=selk(i,'odd'),even=selk(i,'even'))
            if action['odd']==action['even']:assert action['A']==action['odd']
            action['C']=action['A'] if action['odd']==action['even'] else action['U']
            for l in range(1,len(names)):
                d=names[(idx+l)%len(names)]
                action[B[l-1]]=selk(d)
                action[I[l-1]]=selk(d,use=False)
            sel[i]=action
    for d in sel.values():d.update(E5=5,E22=22,E63=63)
    return sel,split

def status(codes):
    N=sum(d['A']!=d['U'] for d in codes.values())
    k=sum(d['C']!=d['U'] for d in codes.values())
    return N,k,F(k,N) if N else F(0),('no_candidates' if not N else 'none_kept' if not k else 'all_kept' if k==N else 'split')
