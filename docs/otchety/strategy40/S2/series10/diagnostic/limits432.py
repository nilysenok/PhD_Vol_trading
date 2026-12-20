"""Only signed order statuses, limits and sizing comparisons. No forecast or return selection."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from series10.access import LOG,TEMP,completed,append,sha


def compare(book,first,day,sig):
    ceiling=1_000_000_000//17
    def balance(rows):
        moves=np.zeros((len(day)+1,17),np.int64)
        for t in rows[rows['q']>0]:
            pos=int(t['day'])+int(t['sell'])//54+1
            moves[pos,t['j']]+=int(t['net'])
        return np.minimum(ceiling,ceiling+moves[:-1].cumsum(axis=0))
    solo=balance(first)
    assert set(book)==set("ABCTUVWLMNPQRHFKJGIE")
    cash=np.minimum.reduce([balance(b) for b in book.values()])
    assert np.less_equal(cash,balance(book['F'])).all()
    for b in book.values():
        idx=b['day'],b['j']
        assert np.all(b['limit']<=cash[idx].clip(min=0))
    results=[Counter(),Counter()]
    def order(r):
        return r[np.argsort(r['trigger_day'])]
    prepared={k:order(r) for k,r in book.items()}
    for n,s in enumerate(first):
        r={k:x[n] for k,x in prepared.items()}
        t,f=r['T'],r['F']
        d,j=int(t['day']),int(t['j'])
        assert all((d,j)==(v['trigger_day'],v['j']) for v in [s,*r.values()])
        assert f['day']==s['day']==d+1 and s['buy']==f['buy']==2
        m=results[int(day[d]>=np.datetime64('2019-01-01'))]
        m['assigned']+=1
        length=int((day[d+1]-day[d])/np.timedelta64(1,'D'))
        m['pause'+str(length)]+=1
        m['single_cash_changed']+=int(solo[d+1,j]!=cash[d+1,j])
        for k in ('limit','posted','q','status'):
            m['single_'+k]+=int(s[k]!=f[k])
        assert cash[d,j]==cash[d+1,j]
        if r['C']['day']==d:
            assert r['K']['day']==d
            continue
        m['events']+=1
        m['interval'+str(length)]+=1
        for key in 'TABCHFKJGIE':
            a=r[key]
            m[key+'_'+str(a['status'])]+=1
            if key=='T':
                continue
            assert a['day']==d+1 and not a['next_net'] and not a['future_net'].any()
            if key in 'CK':
                why=int(sig[key+'episode'][d+1,j])
                h=int(sig[key+'entry'][d+1,j])
                assert 1<=why<=8 and 2<=h<=6
                m[f'{key}:code{why}:slot{h}']+=1
            if a['posted']:
                m[key+'_posted']+=1
                m[key+'_different_limit']+=int(a['limit']!=t['limit'])
                m[key+'_different_amount']+=int(a['posted']!=t['posted'])
                same=r['HJGIE'[int(a['buy'])-2]]
                assert np.array_equal(a,same)
            if a['q'] and t['q']:
                m[key+'_common']+=1
                m[key+'_different_size']+=int(a['q']!=t['q'])
                m[key+'_common_diff_limit']+=int(a['limit']!=t['limit'])
                m[key+'_same_limit_diff_size']+=int(a['limit']==t['limit'] and a['q']!=t['q'])
            m[key+'_after_t_miss']+=int(a['q']>0 and t['q']==0)
    return list(map(dict,results))


def main():
    key='limits432a'
    path=Path(__file__).with_name(key+'.jsonl')
    assert __debug__ and not path.exists()
    signed={}
    for role,attempt,files in [('screen','s432a',['opportunities.npz']),('run','r432a',['signals.npz','base.npz'])]:
        rec,done=completed(LOG,432,role,attempt)
        for f in files:
            signed[attempt+'/'+f]=done['output'][f]
    append(path,key,'START',number=432,inputs=signed,code=sha(Path(__file__)),journal=sha(LOG),
           purpose='limits, observation times and order status only on saved opportunities')
    try:
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        with np.load(TEMP/'r432a/signals.npz') as data:
            day=data['days'].astype('datetime64[D]')
            sig={k+f:data[k+f] for k in 'CK' for f in ('episode','entry')}
        assert str(day[0])=='2015-03-27' and str(day[-1])=='2021-12-30' and len(day)==1709
        with np.load(TEMP/'s432a/opportunities.npz') as prior,np.load(TEMP/'r432a/base.npz') as books:
            result=compare(dict(books),prior['F'],day,sig)
        assert all(sha(TEMP/f)==v for f,v in signed.items())
        append(path,key,'COMPLETE',result=result)
        for x in result:
            print({k:v for k,v in x.items() if v and k[0] not in 'JGIE'})
    except Exception as exc:
        append(path,key,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    main()
