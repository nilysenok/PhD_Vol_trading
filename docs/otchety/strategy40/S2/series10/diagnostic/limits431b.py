"""Reconcile already published reserve limits at the two order times. No forecasts or prices."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from series10.access import LOG,TEMP,completed,append,sha


def explain(ceiling,balances,sales):
    def minimum(b):
        amount=min(ceiling,*b.values())
        return int(amount),sorted([k for k in b if b[k]==amount]+(['cap'] if amount==ceiling else []))
    after={k:int(r)+sales.get(k,(0,0))[1] for k,r in balances.items()}
    old,left=minimum(balances)
    new,right=minimum(after)
    if new==old:
        return None
    who=left if new>old else right
    assert all(k in sales and (sales[k][1]>0)==(new>old) for k in who)
    return dict(delta=new-old,before=left,after=right,sells={k:int(sales[k][0]) for k in who})


def compare(book,first,split):
    ceiling=1_000_000_000//17
    def balance(rows):
        moves=np.zeros((1710,17),np.int64)
        for t in rows[rows['q']>0]:
            pos=int(t['day'])+int(t['sell'])//54+1
            moves[pos,t['j']]+=int(t['net'])
        return ceiling+moves[:-1].cumsum(axis=0)
    solo=balance(first).clip(max=ceiling)
    assert set(book)==set("ABCTUVWLMNPQRHF")
    balances={k:balance(b) for k,b in book.items()}
    cash=np.minimum.reduce(list(balances.values())).clip(max=ceiling)
    executed={}
    for k,b in book.items():
        for r in b[b['q']>0]:
            key=int(r['day'])+int(r['sell'])//54,int(r['j'])
            sales=executed.setdefault(key,{})
            assert k not in sales
            sales[k]=(int(r['sell'])%54,int(r['net']))
    changes=[]
    assert np.less_equal(cash,balance(book['T'])).all()
    for b in book.values():
        idx=b['day'],b['j']
        assert np.all(b['limit']<=cash[idx].clip(min=0))
    results=[Counter(),Counter()]
    def order(r):
        return r[np.argsort(r['trigger_day'])]
    for s,t,a,b,c,h in zip(first,*[order(book[k]) for k in 'TABCH']):
        d,j=int(t['day']),int(t['j'])
        assert all((d,j)==(v['trigger_day'],v['j']) for v in (s,t,a,b,c,h))
        m=results[int(d>=split)]
        m['assigned']+=1
        m['single_cash_changed']+=int(solo[d,j]!=cash[d,j])
        for k in ('limit','posted','q','status'):
            m['single_'+k]+=int(s[k]!=t[k])
        if c['day']==d:
            assert h['day']==d
            continue
        assert h['day']==c['day']==d+1
        m['events']+=1
        diff=int(cash[d+1,j]-cash[d,j])
        sales=executed.get((d,j),{})
        assert all(51<=h<=52 for h,_ in sales.values())
        before={k:int(v[d,j]) for k,v in balances.items()}
        for k,r in before.items():
            assert int(balances[k][d+1,j])==r+sales.get(k,(0,0))[1]
        step=explain(ceiling,before,sales)
        assert (step is None)==(diff==0)
        if step:
            assert step['delta']==diff
            changes.append(dict(d=d,j=j,ordered=bool(c['posted']),**step))
        m['higher']+=int(diff>0)
        m['max_increase']=max(m['max_increase'],diff)
        m['lower']+=int(diff<0)
        m['max_reduction']=max(m['max_reduction'],-diff)
        for k,r in zip('TABCH',(t,a,b,c,h)):
            m[k+'_'+str(r['status'])]+=1
        m['h_limit_changed']+=int(h['limit']!=t['limit'])
        if c['posted']:
            assert c['posted']==h['posted'] and c['limit']==h['limit']
            m['posted']+=1
            m['different_limit']+=int(c['limit']!=t['limit'])
            m['higher_on_order']+=int(diff>0)
            m['lower_on_order']+=int(diff<0)
        m['after_t_miss']+=int(c['q']>0 and t['q']==0)
    return list(map(dict,results)),changes


def main():
    key='limits431b'
    path=Path(__file__).with_name(key+'.jsonl')
    assert __debug__ and not path.exists()
    signed={}
    for role,attempt,files in [('screen','s431a',['opportunities.npz']),('run','r431a',['signals.npz','base.npz'])]:
        rec,done=completed(LOG,431,role,attempt)
        for f in files:
            signed[attempt+'/'+f]=done['output'][f]
    append(path,key,'START',number=431,inputs=signed,code=sha(Path(__file__)),journal=sha(LOG),
           purpose='limits and order status only on saved opportunities, no repeated decisions')
    try:
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        with np.load(TEMP/'r431a/signals.npz') as data:
            day=data['days'].astype('datetime64[D]')
        assert str(day[0])=='2015-03-27' and str(day[-1])=='2021-12-30' and len(day)==1709
        with np.load(TEMP/'s431a/opportunities.npz') as prior,np.load(TEMP/'r431a/base.npz') as books:
            result,changes=compare(dict(books),prior['T'],int((day<np.datetime64('2019-01-01')).sum()))
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        append(path,key,'COMPLETE',result=result,changes=changes)
        print(result,changes)
    except Exception as exc:
        append(path,key,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    main()
