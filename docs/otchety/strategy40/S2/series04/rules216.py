"""Hold calendars resolved by evening instructions before any fills."""
import numpy as np
from series03.rules161 import recovery
from .rules184 import source
from .rules187 import SETS,FILES as PRIOR
from .rules180 import scale,normalized
from .longbook import order

FILES=(*PRIOR,'rules187.py','rules184.py','../series03/rules161.py','../series03/rules152.py','../series03/rules139.py')
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','B',0.),('B','D',0.),('C','B',0.)]
MATCH=False


def assign(w,h,k):
    long=np.zeros(w.shape,int)
    short=np.zeros_like(h)
    for i in np.flatnonzero((w|h).any(1)):
        prior=long[max(0,i-5):i].any(0)
        free=~prior&~short[i-1]
        if k=='A':
            short[i]=free&h[i]
            long[i]=~prior&w[i]
        else:
            long[i]=free&w[i]
            short[i]=free&h[i]&~w[i]
            if k=='C':
                for g in SETS:
                    if (prior[g]|(long[i,g]>0)).any():
                        short[i,g]=False
    late=np.zeros_like(long)
    for i,j in zip(*np.where(long)):
        wait=2 if short[i,j] else int(short[i-1,j])
        late[i+wait,j]=278-wait*54
    return late,short


def rules(p):
    z,s,w=source(p)
    h=recovery(p)
    p.plan={k:assign(w,h.signal,k) for k in 'ABC'}
    p.plan.update(D=(w*278,np.zeros_like(w)),T=(np.zeros(w.shape,int),h.signal))
    orders={}
    for k,(long,short) in p.plan.items():
        shock=np.where(short,h.shock,z)
        spread=np.where(short,h.scale,s)
        a,b=np.where((long>0)&(long<278))
        old=a-(278-long[a,b])//54
        shock[a,b],spread[a,b]=z[old,b],s[old,b]
        orders[k]=order(p,shock,spread,(long>0)|short,np.where(short,62,long))
    return orders


def detail(p,b,arr,cfg):
    extra={}
    for k,h,_ in PAIRS:
        x=b[k]
        duty,short=p.plan[k]
        idx=x['day']+p.first,x['j']
        delay=(duty[idx]>0)&(duty[idx]<278)&(x['q']>0)
        other=b['B']
        m,n=other['day']+p.first,other['j']
        veto=p.plan['B'][1][m,n]&~p.plan['C'][1][m,n]&(other['q']>0)
        took={}
        for row,due in zip(x,duty[idx]):
            if row['q']>0:
                t=row['day']-((278-due)//54 if due else 0)
                took['D' if due else 'T',t,row['j']]=row['net']
        skipped={}
        amount=0
        for rule in 'DT':
            skipped[rule]=0
            for r in b[rule]:
                v=took.pop((rule,r['day'],r['j']),None)
                if v is None:
                    skipped[rule]+=r['net']/100
                else:
                    amount+=(v-r['net'])/100
        assert not took
        assert abs(sum(b[t]['net'].sum() for t in 'DT')/100+amount-sum(skipped.values())-x['net'].sum()/100)<1.e-6
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,b[h])),
                      delays=[(delay&v).sum() for v in (x['day']<p.split,x['day']>=p.split)],
                      veto=[(veto&v).sum() for v in (other['day']<p.split,other['day']>=p.split)],
                      lostW=skipped['D'],lostH=skipped['T'],difference=amount,
                      short=x['net'][short[idx]].sum()/100,
                      independent=min(v.sum()/100 for u in 'DT'
                                      for v in np.split(arr[k]['net']-arr[u]['net'],[p.split])))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,independent=t['independent']>0)


def power(k,s):
    t=s['extra'][k]
    return (k!='A' or min(t['delays'])>=10) and (k!='C' or min(t['veto'])>=10)
