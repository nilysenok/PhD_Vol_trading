"""Independent fixed sign filter and closed-episode stopping recursion."""
import numpy as np
import pandas as pd


def sign_step(state,close,positive=True,ablation=False):
    s={'price':None,'sign':None,'pi':.5,'n':0};s.update(state)
    if not positive:return s
    if not np.isfinite(close):raise ValueError('Nonfinite positive observation')
    previous=s['price'];s['price']=float(close)
    if previous is None or previous==close:return s
    current=1 if close>previous else -1;old=s['sign'];s['sign']=current
    if old is None:return s
    likelihoods=(.7,.5) if ablation else ((.8,.2) if old==1 else (.6,.8))
    if current<0:likelihoods=tuple(1-x for x in likelihoods)
    prediction=s['pi']*.95+(1-s['pi'])*.05
    weights=[prediction*likelihoods[0],(1-prediction)*likelihoods[1]]
    s['pi']=weights[0]/sum(weights);s['n']+=1
    return s


def price_bin(close,r1,amplitude):
    z=(close-r1)/amplitude
    if not np.isfinite(z):raise ValueError('Undefined coordinate')
    return 0 if z<0 else 1 if z<.25 else 2 if z<.5 else 3


def stopping_policy(episodes,fit_time,N=120,ablation=False):
    day=pd.Timestamp(fit_time).normalize()
    eligible=[e for e in episodes if e.get('label_end') is not None and pd.notna(e['label_end']) and pd.Timestamp(e['label_end'])<day]
    selected=sorted(eligible,key=lambda e:(pd.Timestamp(e['label_end']),pd.Timestamp(e['entry_time']),tuple(e['episode_id'])))[-int(N):]
    Q=np.zeros((12,4));V=np.zeros_like(Q);n=np.zeros((12,4),int)
    result=dict(valid=False,reason='cold',Q=Q,V=V,n=n,selected_ids=[e['episode_id'] for e in selected],label_ends=[e['label_end'] for e in selected],fit_time=day)
    if len(selected)<60:return result
    buckets={}
    for e in selected:
        f=np.asarray(e['prices'],float)
        if not np.isfinite(f).all() or np.any(f<=0) or any(not np.isfinite(t['g']) for t in e['transitions']):result['reason']='bad_selected';return result
        for t in e['transitions']:buckets.setdefault((t['k'],0 if ablation else t['b']),[]).append(t)
    for age in reversed(range(12)):
        for b in range(1 if ablation else 4):
            rows=buckets.get((age,b),[]);n[age,b]=len(rows)
            if len(rows)<5:continue
            total=0.
            for row in rows:
                total+=row['g']+(0. if row['terminal'] else V[age+1,0 if ablation else row['next_b']])
            Q[age,b]=total/len(rows);V[age,b]=max(0.,Q[age,b])
    if ablation:
        for b in [1,2,3]:Q[:,b]=Q[:,0];V[:,b]=V[:,0];n[:,b]=n[:,0]
    if not np.isfinite(Q).all() or not np.isfinite(V).all():result['reason']='bad_table';return result
    result['valid']=True;result['reason']='ok'
    return result
