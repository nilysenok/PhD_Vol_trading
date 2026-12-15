"""Pure registered measures and price diagnostics; never normalizes to changed rows."""
from collections import Counter
from fractions import Fraction as Q
from numeric import Expression as E,binary,difference
from math18 import total
from composition import NAMES

MODELS=('R','J','E','L')
PAIRS=(('J','R'),('J','E'),('J','L'),('E','R'),('L','R'),('E','L'))

def weighted(rows):
    n=Counter(r['ticker']for r in rows)
    if set(n)!=set(NAMES):return None
    return [dict(r,weight=Q(1,17*n[r['ticker']]))for r in rows]

def raw_sum(parts):return E(parts=parts)

def mean_diag(rows,which):
    i=MODELS.index(which);parts={k:[]for k in ('MSE_Y','MSE_q','MSE_D','bias_Y','bias_q','bias_D')}
    for r in rows:
        y,b,xp,m=map(binary,(r['Y'],r['B'],r['XP'],r['answer']['mu'][i]))
        e=m-y;q=e/b;a=1-b/xp;w=r['weight']
        for k,v in [('MSE_Y',e*e),('MSE_q',q*q),('MSE_D',a*a*q*q),('bias_Y',e),('bias_q',q),('bias_D',a*q)]:parts[k].append(w*v)
    out={k:raw_sum(v)for k,v in parts.items()}
    out.update(n_eval=len(rows),mu_zero=sum(r['answer']['mu'][i]==0 for r in rows),
        clip_low=sum(r['answer']['mu'][i]<min(r['B'],r['XP'])for r in rows),
        clip_high=sum(r['answer']['mu'][i]>max(r['B'],r['XP'])for r in rows))
    return out

def level(r,menu,m):return r['answer'][menu][MODELS.index(m)]

def price_diag(rows,menu,pair,which):
    if pair not in PAIRS[:3]:raise ValueError('unregistered price comparison')
    i=MODELS.index(which);p=[];mse=[];bias=[];d2=[];changed=0;mass=[]
    for r in rows:
        f,g=binary(level(r,menu,pair[0])),binary(level(r,menu,pair[1]))
        y,m=binary(r['Y']),binary(r['answer']['mu'][i]);w=r['weight'];d=1/g-1/f
        p.append(difference(m,f,g)*w);mse.append(w*d*d*(y-m)**2);bias.append(w*(m-y)*d);d2.append(w*d*d)
        changed+=int(f!=g)
        if f!=g:mass.append(w)
    ss=raw_sum(d2)
    return dict(meanDhat=sum(p,E()),MSE_price=raw_sum(mse),bias_price=raw_sum(bias),sum_d2=ss,
                n_eval=len(rows),n_changed=changed,changed_mass=total(mass),
                price_status='degenerate_price'if ss.sign()==0 else'available')

def feature_diag(rows):
    valid=[r for r in rows if r['answer']['ready_meta']and r['answer']['ready_T']]
    counts=Counter(r['ticker']for r in valid);n=len(valid)
    zeros=sum(r['answer']['eta']==0 for r in valid)
    if set(counts)!=set(NAMES):return dict(n=n,zero_count=zeros,status='NA',reason='missing_feature_name')
    aa=[];bb=[];zz=[]
    for r in valid:
        a=r['answer'];w=Q(1,17*counts[r['ticker']]);z=a['z'];pred=a['zhat'];bar=r['zbar']
        aa.append(w*(pred-z)**2);bb.append(w*(bar-z)**2)
        zz.append(w*int(a['eta']==0))
    mse,const=total(aa),total(bb)
    return dict(n=n,zero_count=zeros,status='available',MSE_pred=mse,MSE_const=const,
        gain=const-mse,residual_mse=mse,zero_mass=total(zz),
        R2=1-mse/const if const else None,reason=''if const else'zero_constant_error')

def Qh(row):
    a=row['answer']
    return bool(a['ready_meta']and a['ready_T']and a['varz']>0 and row['B']!=row['XP'])

def structural(rows,fit_all,outer):
    if not fit_all:return'unavailable'
    q=[r for r in rows if Qh(r)]
    u=[r for r in q if r['answer']['eta']!=0 and r['answer']['z']!=r['answer']['z_next']]
    if not q or not u:return'unavailable'
    if outer and len({r['ticker']for r in u})<9:return'insufficient_support'
    return'available'

def common_winners(rows):
    sets=[]
    for base in ('R','E','L'):
        values={n:[]for n in NAMES};changed=set()
        for r in rows:
            a=r['answer'];j=MODELS.index(base)
            delta=difference(binary(r['Y']),binary(a['S'][1]),binary(a['S'][j]))*r['weight']
            values[r['ticker']].append(delta)
            if Qh(r)and a['mu'][1]!=a['mu'][j]and a['S'][1]!=a['S'][j]:changed.add(r['ticker'])
        sets.append({n for n in changed if(sum(values[n],E())*17-Q(1,10**10)).sign()>0})
    return set.intersection(*sets)
