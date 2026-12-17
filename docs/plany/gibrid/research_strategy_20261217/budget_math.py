"""Pure hindsight group-constant capacity on fixed M17 cells; not forecasts."""
import math
import numpy as np

RULES=('LJ','A841','L841','S841','K841')
LABELS=dict(A841='ALJ',L841='LLJ',S841='SLJ',K841='KLJ')
TOL=1e-11


def qlike(r):
    z=r-1.
    return math.fsum((z,-math.log1p(z))) if abs(z)<.5 else math.fsum((r,-1.,-math.log(r)))


def groups(r,w,label):
    records=[]
    for key in sorted(set(label.tolist())):
        at=label==key;ww=w[at];rr=r[at]
        W=math.fsum(ww);A=math.fsum(float(a)*float(b) for a,b in zip(ww,rr))
        if W<=0:raise ValueError('BUDGET_EMPTY_GROUP')
        m=A/W;gain=W*qlike(m);base=math.fsum(float(a)*qlike(float(b)) for a,b in zip(ww,rr))
        if gain < -TOL or gain > base+TOL:raise ArithmeticError('BUDGET_GROUP_IDENTITY')
        records.append(dict(group=str(key),cells=int(at.sum()),W=W,A=A,b=math.log(m),
            baseline_loss=base,oracle_gain=gain,oracle_loss=math.fsum((base,-gain))))
    return records


def analyze(key,data):
    mask=np.asarray(data['original_mask']);weight=np.asarray(data['original_weights'],float)
    if mask.dtype!=bool or mask.ndim!=2 or weight.shape!=mask.shape:raise ValueError('BUDGET_MASK')
    if not np.isfinite(weight[mask]).all() or (weight[mask]<=0).any():raise ValueError('BUDGET_WEIGHTS')
    if abs(math.fsum(weight[mask])-1.)>TOL:raise ValueError('BUDGET_ORIGINAL_M17_MASS')
    origin=np.asarray(data['origin'],dtype='datetime64[D]');names=np.asarray(data['names'])
    v=np.asarray(data['actual_target_dates'],dtype='datetime64[D]')
    tag,year,h=key.split('_');h=int(h);end=np.datetime64(year+'-12-31')
    s=np.broadcast_to(origin[:,None],mask.shape)
    if data['context']['key']!=key or origin.shape!=(mask.shape[0],) or names.shape!=(mask.shape[1],):raise ValueError('BUDGET_DOMAIN')
    if np.isnat(v[mask]).any() or (v[mask]<=s[mask]).any() or (v[mask]>end).any() or ((origin.astype('datetime64[Y]').astype(str))!=year).any():raise ValueError('BUDGET_OUTER_DEV_CLOCK')
    base=np.asarray(data['contrasts']['ALJ']['cells']['rho'],float)[mask];w=weight[mask]
    if not np.isfinite(base).all() or (base<=0).any():raise ValueError('BUDGET_POSITIVE_RHO')
    labels=dict(overall=np.full(len(base),'ALL'),origin=s[mask].astype(str),target_date=v[mask].astype(str),
        name=np.broadcast_to(names[None,:],mask.shape)[mask])
    summary,detail=[],[]
    for rule in RULES:
        if rule=='LJ':r=base
        else:
            record=data['contrasts'][LABELS[rule]]['cells']
            np.testing.assert_array_equal(np.asarray(record['rho'])[mask],base)
            b=np.asarray(record['logratio'],float)[mask]
            r=np.array([float(x)*math.exp(-float(y)) for x,y in zip(base,b)])
        if not np.isfinite(r).all() or (r<=0).any():raise ArithmeticError('BUDGET_RECONSTRUCTED_RHO')
        rows={kind:groups(r,w,label) for kind,label in labels.items()}
        gains={kind:math.fsum(row['oracle_gain'] for row in values) for kind,values in rows.items()}
        baseline=math.fsum(row['baseline_loss'] for row in rows['overall'])
        if any(gains[g]+TOL<gains['overall'] for g in ('origin','target_date','name')):raise ArithmeticError('BUDGET_NESTED_ANCHOR')
        summary.append(dict(key=key,branch=tag,year=int(year),h=h,baseline=rule,baseline_loss=baseline,
            overall_oracle_gain=gains['overall'],origin_oracle_gain=gains['origin'],
            target_date_oracle_gain=gains['target_date'],name_oracle_gain=gains['name'],
            origin_oracle_loss=baseline-gains['origin'],target_date_oracle_loss=baseline-gains['target_date'],
            name_oracle_loss=baseline-gains['name'],cells=len(r)))
        detail.extend(dict(key=key,baseline=rule,partition=kind,**row) for kind,values in rows.items() for row in values)
    carriers=[(tag,str(names[i]),str(v[t,i]),h) for t,i in zip(*np.where(mask))]
    return summary,detail,carriers


def overlaps(carriers):
    episodes={};dates={};members={}
    for tag,name,day,h in carriers:
        episodes.setdefault((tag,name,day),set()).add(h)
        dates.setdefault(tag,set()).add(day);members[tag]=members.get(tag,0)+1
    return [dict(branch=tag,cell_members=members[tag],unique_name_target_episodes=sum(k[0]==tag for k in episodes),
        multiple_horizon_episodes=sum(k[0]==tag and len(v)>1 for k,v in episodes.items()),
        three_horizon_episodes=sum(k[0]==tag and len(v)==3 for k,v in episodes.items()),
        unique_target_dates=len(dates[tag]),max_horizon_multiplicity=max(len(v) for k,v in episodes.items() if k[0]==tag)) for tag in sorted(members)]
