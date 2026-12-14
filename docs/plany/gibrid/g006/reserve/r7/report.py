"""Diagnostic use of outcomes after all queries are frozen."""
from decimal import Decimal as D,localcontext
from collections import defaultdict,Counter
import pandas as pd
from model import PREC,Z,O,RULES,ANCHORS,same

PARTS=['total','day','within']
CONTRASTS='V_I I_N V_N V_A N_A Xmean_A A_B A_C B_C'.split()
REQUIRED={'A':['V_A','Xmean_A'],'B':['A_B'],'C':['A_C'],'increment':['N_A']}
EPS=D('1e-55')


def positive(x):
    return int(x>EPS)


def mean(a):
    return sum(a)/len(a)


def decompose(z,lnz,groups,weights):
    total=[x-1-y for x,y in zip(z,lnz)]
    day=[Z]*len(z)
    within=[Z]*len(z)
    for indices in groups.values():
        w=sum(weights[i] for i in indices)
        m=sum(z[i]*weights[i] for i in indices)/w
        lm=m.ln()
        d=m-1-lm
        for i in indices:
            day[i]=d
            within[i]=z[i]/m-1-lnz[i]+lm
        same(sum(weights[i]*total[i] for i in indices),
             sum(weights[i]*(day[i]+within[i]) for i in indices))
    same(sum(x*y for x,y in zip(weights,total)),sum(x*(y+t) for x,y,t in zip(weights,day,within)))
    return [total,day,within]


def once(p,anchor,scale,out):
    labels=p.ticker.tolist()
    dates=p.tp.tolist()
    quarters=p.quarter.tolist()
    targets=[D(float(y)) for y in p.rv]
    values={}
    for rule in RULES:
        z=[x/y for x,y in zip(targets,p[scale+'_'+rule])]
        values[rule]=(z,[x.ln() for x in z])
    for q in (0,2,3,4):
        spec=dict(anchor=anchor,scale=scale,quarter=q)
        idx=[i for i,k in enumerate(quarters) if not q or k==q]
        per=defaultdict(list)
        groups=defaultdict(list)
        for k,i in enumerate(idx):
            per[labels[i]].append(k)
            groups[dates[i]].append(k)
        if len(per)!=17:
            raise ValueError('incomplete evaluation')
        weights=[O/(17*len(per[labels[i]])) for i in idx]
        same(sum(weights),O)
        def averages(x):
            return sum(a*b for a,b in zip(weights,x))
        parts={}
        for rule,(z,lnz) in values.items():
            d=decompose([z[i] for i in idx],[lnz[i] for i in idx],groups,weights)
            parts[rule]=d
            score=dict(zip(PARTS,map(averages,d)))
            out['scores'].append(dict(**spec,rule=rule,**score))
            if not q:
                repeat=anchor=='K14' and rule in ['V','I']
                out['registry'].append(dict(anchor=anchor,scale=scale,rule=rule,
                    total=score['total'],repeat=repeat,period='val2018',h=22,
                    full=0,test2019=0,attempt=1,shift=rule.startswith('X')))
        for pair in CONTRASTS:
            a,b=pair.split('_')
            for j,part in enumerate(PARTS):
                base=dict(**spec,contrast=pair,part=part)
                if a=='Xmean':
                    xs=[parts[key][j] for key in RULES if key.startswith('X')]
                    diff=[sum(x-y for x in w)/16 for y,w in zip(parts[b][j],zip(*xs))]
                else:
                    diff=[x-y for x,y in zip(parts[a][j],parts[b][j])]
                gain=averages(diff)
                out['contrasts'].append(dict(**base,ticker='M17',gain=gain))
                effects=[]
                for name,ids in sorted(per.items()):
                    effect=mean([diff[i] for i in ids])
                    effects.append(effect)
                    out['contrasts'].append(dict(**base,ticker=name,gain=effect))
                same(mean(effects),gain)
                if not q and j==0:
                    contrib=[sum(weights[i]*diff[i] for i in ids) for ids in groups.values()]
                    same(sum(contrib),gain)
                    s=sum(map(abs,contrib))
                    out['concentration'].append(dict(**base,top_share=max(map(abs,contrib))/s if s else Z,
                                                    sum_abs=s))


def summarize(rows,stats):
    with localcontext() as ctx:
        ctx.prec=PREC
        out=defaultdict(list)
        adequate=all(x>0 for x in stats['T'])
        for anchor in ANCHORS:
            for scale in ('raw','clip'):
                once(rows[rows.anchor==anchor],anchor,scale,out)
        g={(r['anchor'],r['scale'],r['quarter'],r['contrast'],r['part'],r['ticker']):r['gain']
           for r in out['contrasts']}
        for (a,s,q,c,p,name),x in g.items():
            if s=='clip':
                out['projection'].append(dict(anchor=a,quarter=q,contrast=c,part=p,ticker=name,
                                              delta=x-g[a,'raw',q,c,p,name]))
        roster=sorted(set(rows.ticker))
        for a in ANCHORS:
            for s in ('raw','clip'):
                for c in CONTRASTS:
                    for part in PARTS:
                        def metric(q=0,name='M17'):
                            return g[a,s,q,c,part,name]
                        gain=metric()
                        quarters=sum(positive(metric(q)) for q in (2,3,4))
                        names=sum(positive(metric(name=i)) for i in roster)
                        passed=bool(positive(gain) and quarters>=2 and names>=9 and adequate)
                        out['tests'].append(dict(anchor=a,scale=s,contrast=c,part=part,
                                                 gain=gain,quarters=quarters,names=names,passed=passed))
        for h,cont in REQUIRED.items():
            passed=[]
            for a in ANCHORS:
                sub=[r for r in out['tests'] if r['anchor']==a and r['contrast'] in cont and
                     (r['part']=='total' or h=='A' and r['part']=='within')]
                assert len(sub)==(8 if h=='A' else 2)
                passed.append(all(r['passed'] for r in sub))
                out['hypotheses'].append(dict(hypothesis=h,anchor=a,supported=adequate,passed=passed[-1]))
            out['hypotheses'].append(dict(hypothesis=h,anchor='both',supported=adequate,passed=all(passed)))
        assert len(out['registry'])==88
        return {k:pd.DataFrame(v) for k,v in out.items()}
