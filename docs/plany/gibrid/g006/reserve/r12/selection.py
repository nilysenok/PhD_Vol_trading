"""Fixed per-block decisions on mature personal histories only."""
from datetime import date
from fractions import Fraction as Q
from itertools import combinations
from math import fsum
from exact import Cost,components,average

NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
MEM=(5,22,63)
BRK=date(2015,1,20)
B=['B%02d'%j for j in range(1,17)]
I=['I%02d'%j for j in range(1,17)]
POLICIES=['E5','E22','E63','U','A','I','C']+B+I
CONTRASTS=['A/U','A/Bbar','I/Ibar','C/R','C/A','C/U']


def quarter(d):
    return f'{d.year}Q{(d.month-1)//3+1}'


def blocks(end):
    for year in range(2015,end):
        for m in (1,4,7,10):
            cut=date(year,m,1)
            stop=date(year,m+3,1) if m<10 else date(year+1,1,1)
            yield quarter(cut),cut,stop
    yield str(end),date(end,1,1),date(end+1,1,1)


def experts(history,name):
    levels={}
    for t,_,rv in history:
        if rv<0:
            raise ValueError('negative RV')
    for k,(t,_,rv) in enumerate(history):
        prices={}
        fb={}
        for j in MEM:
            window=history[max(0,k-j):k]
            broken=name=='IRAO' and any(d==BRK for d,_,_ in window)
            value=fsum(x for _,_,x in window)/j if len(window)==j and not broken else 0.
            reason='window'
            if value<=0:
                prev=[x for d,_,x in history[:k] if name!='IRAO' or d!=BRK]
                value=fsum(prev)/len(prev) if prev else 0.
                reason='expanding'
                if value<=0:
                    value=1e-4
                    reason='prior'
            prices[j]=value
            fb[j]=reason
        levels[t]=prices,fb
    return levels


def training(history,levels,name,cut):
    pre=[(t,x) for t,_,x in history if t<cut]
    pairs={}
    for (t,_),(v,y) in zip(pre,pre[22:]):
        if quarter(t)==quarter(v) and not (name=='IRAO' and v==BRK):
            pairs.setdefault(quarter(t),[]).append((t,v,y,levels[t][0]))
    return pairs


def choose(u,k,proofs,label):
    values={j:u[j].shift(k[j]) for j in MEM}
    best=MEM[0]
    for j in MEM[1:]:
        if values[j].difference(values[best],proofs,f'{label} {j} vs {best}')<0:
            best=j
    return best


def routing(mapping):
    N=sum(d['U']!=d['A'] for d in mapping.values())
    k=sum(d['U']!=d['C'] for d in mapping.values())
    assert 0<=k<=N
    status='no_candidates' if not N else 'none_kept' if not k else 'all_kept' if k==N else 'split'
    return N,k,Q(k,N) if N else Q(0),status


def assign(names,estimates,count,proofs):
    result={}
    zeros={j:Q(0) for j in MEM}
    flat={j:Cost() for j in MEM}
    for i,name in enumerate(names):
        d={f'E{j}':j for j in MEM}
        if count<2:
            d.update({x:22 for x in POLICIES[3:]+['odd','even']})
        else:
            vals=estimates[name]
            u,k=vals['all']
            d['U']=choose(u,zeros,proofs,name+' U')
            d['A']=choose(u,k,proofs,name+' A')
            d['I']=choose(flat,k,proofs,name+' I')
            for split in ['odd','even']:
                d[split]=choose(u,vals[split][1],proofs,name+' '+split)
            if d['odd']==d['even']:
                assert d['A']==d['odd']
            d['C']=d['A'] if d['odd']==d['even']==d['A'] else d['U']
            for l in range(1,len(names)):
                other=names[(i+l)%len(names)]
                donor=estimates[other]['all'][1]
                d[B[l-1]]=choose(u,donor,proofs,name+' '+B[l-1])
                d[I[l-1]]=choose(flat,donor,proofs,name+' '+I[l-1])
        result[name]=d
    return result


def estimate(pairs,quarters):
    names=list(pairs)
    metadata=[]
    overlap=[]
    common=[]
    for q in quarters:
        targets={}
        ready=all(pairs[t].get(q) for t in names)
        if ready:
            common.append(q)
        for t in names:
            s=pairs[t].get(q,[])
            targets[t]={a[1] for a in s}
            metadata.append(dict(ticker=t,quarter=q,n=len(s),common=ready,
                                 t_min=s[0][0] if s else '',t_max=s[-1][0] if s else '',
                                 v_min=s[0][1] if s else '',v_max=s[-1][1] if s else ''))
        for i,j in combinations(names,2):
            a,b=targets[i],targets[j]
            overlap.append(dict(quarter=q,i=i,j=j,intersection=len(a&b),union=len(a|b),
                                jaccard=len(a&b)/len(a|b) if a|b else None))
    params=[]
    estimates={}
    for t in names:
        local={}
        for q in common:
            rows=[(y,values) for _,_,y,values in pairs[t][q]]
            local[q]={j:components(rows,j) for j in MEM}
            for j,(u,k,_) in local[q].items():
                params.append(dict(ticker=t,quarter=q,j=j,n=len(rows),U=u.value(),K=float(k)))
        estimates[t]={}
        for label,qs in [('all',common),('odd',common[::2]),('even',common[1::2])]:
            u,k={},{}
            for j in MEM:
                if qs:
                    u[j]=average([local[q][j][0] for q in qs])
                    k[j]=sum(local[q][j][1] for q in qs)/len(qs)
                params.append(dict(ticker=t,quarter=label,j=j,n=len(qs),
                                   U=u[j].value() if qs else None,K=float(k[j]) if qs else None))
            estimates[t][label]=u,k
    return common,estimates,params,metadata,overlap
