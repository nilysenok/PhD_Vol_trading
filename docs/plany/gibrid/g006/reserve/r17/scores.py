"""Registered scores/contrasts only; exact weights and directed logarithms."""
from collections import defaultdict
from fractions import Fraction as Q
from numeric import I,loss,total
from expression import evaluate,gains
from rational_sum import tree_sum
from linear import mean
from model import quarter


def w(r):return Q(int(r['num']),int(r['den']))


def available(rows):
    good=[r for r in rows if r['status']=='ok']
    names={r['ticker'] for r in rows}
    counts={n:sum(r['ticker']==n for r in good) for n in names}
    if len(names)!=17 or not all(counts.values()):return None
    for r in good:
        if w(r)!=Q(1,17*counts[r['ticker']]):raise ValueError('not M17')
    return good


def score(rows,field):
    if not rows:return None
    byname=defaultdict(list);bydate=defaultdict(list)
    terms=[];mse=[];mae=[]
    for r in rows:
        a,y,f=w(r),Q(r['Y']),Q(r[field])
        terms.append(a*loss(y,f));mse.append(a*(y-f)**2);mae.append(a*abs(y-f))
        byname[r['ticker']].append((y-f)**2)
        bydate[r['tp']].append((a,y/f))
    day=[];within=[]
    for group in bydate.values():
        mass=tree_sum(a for a,z in group)
        avg=tree_sum(a*z for a,z in group)/mass
        day.append(mass*loss(avg,1))
        within.extend((-a,z/avg) for a,z in group)
    absolute=total(terms);d=total(day);personal=evaluate(0,within)
    if (d+personal).hi<absolute.lo or (d+personal).lo>absolute.hi:
        raise ArithmeticError('absolute day/within identity')
    return dict(qlike=absolute,mse=I.of(tree_sum(mse)),mae=I.of(tree_sum(mae)),
                rmse=total(I.of(mean(v)).sqrt() for v in byname.values())/17,
                day=d,within=personal,n=len(rows))


def mean_diagnostic(rows,key):
    if not rows:return None
    eY=[];eq=[];ed=[];vY=[];vq=[];vd=[]
    for r in rows:
        a=w(r);B=Q(r['B']);slope=1-B/Q(r['XP'])
        e=Q(r['mu'+key])-Q(r['Y']);q=e/B;d=slope*q
        eY.append(a*e);eq.append(a*q);ed.append(a*d)
        vY.append(a*e**2);vq.append(a*q**2);vd.append(a*d**2)
    out={k:I.of(tree_sum(v)) for k,v in
            [('MSE_Y',vY),('MSE_q',vq),('MSE_D',vd),('bias_Y',eY),('bias_q',eq),('bias_D',ed)]}
    out.update(n=len(rows),mu_zero=sum(r['mu'+key]==0 for r in rows),
               clip_low=sum(r['mu'+key]<min(r['B'],r['XP']) for r in rows),
               clip_high=sum(r['mu'+key]>max(r['B'],r['XP']) for r in rows))
    return out


def feature_diagnostic(rows,fits):
    groups=defaultdict(list)
    for r in rows:
        if r['ready_T'] and r['ready_meta']:groups[r['ticker']].append(r)
    if len(groups)!=17 or not all(groups.values()):return dict(reason='missing_feature_name')
    pred=[];constant=[];res=[];zero_mass=[];zeros=0;n=0
    for name,group in groups.items():
        wt=Q(1,17*len(group));bar=fits[name].bbar
        for r in group:
            b=Q(r['b']);hat=r['_bhat'];eta=r['_eta']
            pred.append(wt*(hat-b)**2);constant.append(wt*(bar-b)**2)
            res.append(wt*eta**2);zeros+=eta==0;n+=1
            zero_mass.append(wt*int(eta==0))
    p,c=tree_sum(pred),tree_sum(constant)
    out=dict(mse_pred=I.of(p),mse_constant=I.of(c),gain=I.of(c-p),
             residual_mse=I.of(tree_sum(res)),n=n,zero_residual=zeros,
             zero_fraction=I.of(tree_sum(zero_mass)))
    if c:out['R2']=I.of(1-p/c)
    else:out.update(R2=None,reason='zero_constant_error')
    return out


def within_names(rows,new,base):
    dates=defaultdict(list);linear=defaultdict(list);logs=defaultdict(list)
    for r in rows:dates[r['tp']].append(r)
    all_logs=[]
    for group in dates.values():
        mass=tree_sum(w(r) for r in group)
        b0=tree_sum(w(r)*Q(r['Y'])/Q(r[base]) for r in group)/mass
        b1=tree_sum(w(r)*Q(r['Y'])/Q(r[new]) for r in group)/mass
        for r in group:
            a=w(r);z0=Q(r['Y'])/Q(r[base])/b0;z1=Q(r['Y'])/Q(r[new])/b1
            name=r['ticker'];linear[name].append(a*(z0-z1));logs[name].append((a,z1/z0))
            all_logs.append((a,z1/z0))
    return {n:evaluate(tree_sum(v),logs[n]) for n,v in linear.items()},evaluate(0,all_logs)


def eligibility(r,new,base):
    n,b=new[1:],base[1:]
    return bool(r['ready_meta'] and r['ready_T'] and r['var_b_positive']
                and r['B']!=r['XP'] and r['mu'+n]!=r['mu'+b])


def contrast(rows,new,base):
    if not rows:return None
    items=[];byname=defaultdict(list);bydate=defaultdict(list);groups=defaultdict(list)
    positive=[];negative=[];eligible_items=[];eligible_names=set();named=defaultdict(dict)
    up_gain=[];up_harm=[];down_gain=[];down_harm=[]
    counts=dict(eligible_rows=0,changed_rows=0,up=0,down=0)
    for r in rows:
        a=w(r);y,b,f=Q(r['Y']),Q(r[base]),Q(r[new]);item=(a,y,b,f)
        items.append(item);byname[r['ticker']].append(item);bydate[r['tp']].append(item)
        groups[r['ticker'],quarter(r['s'])].append(item)
        e=eligibility(r,new,base);changed=f!=b
        counts['eligible_rows']+=e;counts['changed_rows']+=changed
        if e:eligible_items.append(item)
        if e and changed:eligible_names.add(r['ticker'])
        v=gains([item]);sg=v.sign()
        if sg>0:positive.append(v)
        elif sg<0:negative.append(-v)
        if changed:
            side='up' if f>b else 'down';counts[side]+=1
            if side=='up':(up_gain if sg>0 else up_harm).append(v if sg>0 else -v)
            else:(down_gain if sg>0 else down_harm).append(v if sg>0 else -v)
    logs=[(a,b/f) for a,y,b,f in items]
    pterms=[];jterms=[];name_j=defaultdict(list);name_p=defaultdict(list)
    for (name,q),group in groups.items():
        my=mean(y for a,y,b,f in group)
        pj=tree_sum(a*my*(1/b-1/f) for a,y,b,f in group)
        jj=tree_sum(a*(y-my)*(1/b-1/f) for a,y,b,f in group)
        pterms.append(pj);jterms.append(jj);name_j[name].append(jj);name_p[name].append(pj)
    D=gains(items);P=evaluate(tree_sum(pterms),logs);J=I.of(tree_sum(jterms))
    if (P+J).hi<D.lo or (P+J).lo>D.hi:raise ArithmeticError('D=P+J')
    personal,within=within_names(rows,new,base)
    for name,vals in byname.items():
        selected=[r for r in rows if r['ticker']==name]
        idx=[v for r,v in zip(selected,vals) if eligibility(r,new,base)]
        nd=gains(vals)
        named[name]=dict(D=nd,mean_gain=nd*17,J=I.of(tree_sum(name_j[name])),
                         P=evaluate(tree_sum(name_p[name]),[(a,b/f) for a,y,b,f in vals]),
                         within_gain=personal[name],eligible_gain=gains(idx),
                         eligible_changed=int(name in eligible_names))
    dates={s:gains(v) for s,v in bydate.items()}
    top=min(dates)
    for s in sorted(dates):
        if s==top:continue
        ca,cb=dates[top].sign(),dates[s].sign()
        v=gains([(ca*a,y,b,f) for a,y,b,f in bydate[top]]+
                [(-cb*a,y,b,f) for a,y,b,f in bydate[s]])
        if v.sign()<0:top=s
    without=gains([v for s,values in bydate.items() if s!=top for v in values])
    sum_abs=total(v if v.sign()>=0 else -v for v in dates.values())
    top_abs=dates[top] if dates[top].sign()>=0 else -dates[top]
    top_share=top_abs/sum_abs if sum_abs.sign() else I.of(0)
    return dict(D=D,P=P,J=J,within_gain=within,eligible_gain=gains(eligible_items),
                gain=total(positive),harm=total(negative),eligible_names=len(eligible_names),
                up_gain=total(up_gain),up_harm=total(up_harm),down_gain=total(down_gain),
                down_harm=total(down_harm),max_date=top,without_max=without,
                max_date_share=top_share,**counts),named,dates


def serialize(data):
    out={}
    for k,v in data.items():
        if isinstance(v,I):out[k]=v.export();out[k+'_lo'],out[k+'_hi']=v.bounds()
        elif v is None:out[k]=''
        else:out[k]=v
    return out


def mean_gain(rows,new,base):
    n,b=new[1:],base[1:]
    sy=[];sd=[]
    for r in rows:
        a=w(r);B=Q(r['B']);slope=1-B/Q(r['XP'])
        y=Q(r['Y']);e0=Q(r['mu'+b])-y;e1=Q(r['mu'+n])-y
        delta=e0**2-e1**2
        sy.append(a*delta);sd.append(a*slope**2*delta/B**2)
    return dict(mean_gain_Y=I.of(tree_sum(sy)),mean_gain_D=I.of(tree_sum(sd)))


def action_interaction(rows,base,cbase):
    rational=[];logs=[]
    for r in rows:
        a=w(r);y=Q(r['Y']);s0,s1,c0,c1=(Q(r[k]) for k in (base,'S1',cbase,'C1'))
        rational.append(a*y*(1/s0-1/s1-1/c0+1/c1))
        logs.append((a,s0*c1/(s1*c0)))
    return evaluate(tree_sum(rational),logs)
