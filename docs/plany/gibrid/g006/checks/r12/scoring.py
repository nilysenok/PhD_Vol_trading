"""Independent exact-action accounting for weights, date and ticker decompositions."""
from selector import *
from exact import loss
from collections import defaultdict

def avg(seq):return join(seq).scale(F(1,len(seq)))

def decompose(values):
    # values = list of (W, ratio); contributions retain panel weights.
    mass=sum(w for w,x in values)
    z=sum(w*x for w,x in values)/mass
    return [(loss(x).scale(w),loss(z).scale(w),loss(x/z).scale(w)) for w,x in values]

def price(obs,actions,alpha):
    # observations indexed by tp, then (ticker,origin,rv,E_j,weight)
    allocations=defaultdict(list)
    same=defaultdict(dict)
    for d,rows in obs.items():
        local={}
        for rule in ACTIONS:
            signature=tuple(actions[t][rule] for t,_,_,_,_ in rows)
            if signature not in local:
                local[signature]=decompose([(w,F(y)/F(E[j])) for j,(t,_,y,E,w) in zip(signature,rows)])
            for (t,o,_,E,w),r in zip(rows,local[signature]):
                allocations[rule].append((t,d,*r))
                same[t,d][rule]=E[actions[t][rule]]
    result={}
    for rule in ACTIONS:
        result[rule]=[join(a[i] for a in allocations[rule]) for i in range(2,5)]
        low,high=(result[rule][0]-result[rule][1]-result[rule][2]).bound();assert low<=0<=high
    for name,rules in [('Bbar',B),('Ibar',I)]:
        result[name]=[avg([result[r][i] for r in rules]) for i in range(3)]
    result['R']=[result['A'][0].scale(alpha)+result['U'][0].scale(1-alpha)]
    return allocations,result,same

def contrast(rule,alloc,same,alpha):
    name,ref=rule.split("/")
    refs={'R':{'A':alpha,'U':1-alpha},'Bbar':{k:F(1,16) for k in B},'Ibar':{k:F(1,16) for k in I}}.get(ref,{ref:1})
    bydate=defaultdict(list)
    byt=defaultdict(list)
    changed=Counter()
    for i,row in enumerate(alloc[name]):
        ticker,date=row[:2]
        regs={k:w for k,w in refs.items() if w}
        n=1 if ref=='R' else 3
        if any(same[ticker,date][k]!=same[ticker,date][name] for k in regs):
            changed[ticker]+=1
        effects=[join(alloc[k][i][j+2].scale(w) for k,w in regs.items())-row[j+2] for j in range(n)]
        byt[ticker].append((date,effects))
        bydate[date].append(effects[0])
    tp={k:join(v) for k,v in bydate.items()}
    names={k:[join(vals) for vals in zip(*(x for d,x in entries))] for k,entries in byt.items()}
    return names,tp,changed,byt

def contributions(obs,actions):
    by=defaultdict(list)
    for date,rows in obs.items():
        for i,t,y,e,w in rows:by[i,t.to_period('Q')].append((y,e[5],e[22],e[63]))
    out=defaultdict(lambda:[F(0),F(0)])
    for (i,q),data in by.items():
        ctrl=L.index(actions[i]['U']);model=L.index(actions[i]['A'])
        if ctrl==model:
            out[i]
            continue
        p=estimate(data)
        for k in range(2):
            out[i][k]+=(p[ctrl][k+1]-p[model][k+1])*len(data)
    for i,(k,j) in out.items():
        n=sum(len(v) for (a,q),v in by.items() if a==i)
        out[i]=[k/(17*n),j/(17*n),(k-j)/(17*n)]
    return out

from collections import Counter

def concentration(entries):
    a=[abs(u.val()) for u in entries]
    return max(a)/fsum(a) if fsum(a) else None

def assess(obs,actions,alpha,external):
    a,v,s=price(obs,actions,alpha)
    m=contributions(obs,actions)
    rows=[];date_rows=[];marks={}
    def emit(kind,name,i,raw,changed=None,con=None,parts=()):
        numbers=[x.val() if x is not None else None for x in raw]
        rec=dict(rule=name,kind=kind,ticker=i,m17=numbers[0],attempts=int(kind=="loss"),
                 changed=changed,concentration=con,full_openings=0,test2019_openings=0)
        if len(raw)==3:rec.update(day=numbers[1],within=numbers[2])
        if parts:rec.update(K=float(parts[0]),J=float(parts[1]),K_minus_J=float(parts[2]))
        rows.append(rec)
    for name in ACTIONS+['Bbar','Ibar','R']:emit("loss" if name in ACTIONS else "expectation",name,"",v[name])
    for name in CONTRAST:
        nums,days,changed,dated=contrast(name,a,s,alpha)
        raw=[join(x) for x in zip(*nums.values())]
        for date,d in days.items():date_rows.append(dict(rule=name,tp=date,gain=d.val()))
        parts=[sum(x) for x in zip(*m.values())] if name=='A/U' else []
        emit("contrast",name,"",raw,sum(changed.values()),concentration(days.values()),parts)
        winners=set()
        for i,rec in nums.items():
            if rec[0].sign()>0 and changed[i]:winners.add(i)
            if external:emit("name",name,i,rec,changed[i],concentration(x[0] for _,x in dated[i]),m[i] if parts else [])
        marks[name]=dict(wins=winners,positive=raw[0].sign()>0,within=(raw[2].sign()>0 if len(raw)==3 else None),
            changed=sum(v>0 for v in changed.values()),alignment=(parts[0]>0 and parts[1]>0 if parts else None))
    return rows,date_rows,marks
