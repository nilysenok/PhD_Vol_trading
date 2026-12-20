"""Verify the embargo after refusal, split by announcement, and net liquidation of all positions."""
import numpy as np
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import protect
from series07.verify_final import flow_check
from .verify_metal import delay_proof
from .renewal_check import reconstruct,analyze,event,length
from .rules434 import BOOKS,CONTRASTS,BANDS,EXCLUDE


def verify434(p,sig):
    def slot(key,i,j,h):
        return h,True
    entry=protect(p,sig,p.short,'X',slot,{})
    old=p.submitted
    template=dict(sig)
    long=BOOKS.replace('X','')
    for k in long:
        assert np.all(sig[k+'anchor']==440)
        template[k+'anchor']=sig['Xanchor']
    entry.update(protect(p,template,p.raw,long,slot,{}))
    current=p.submitted
    p.submitted=lambda row,k,*args:(old if k=='X' else current)(row,k,*args)
    assert all(np.array_equal(sig[k+'entry'],entry[k]) for k in BOOKS)
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert entry[k][i-p.first,j]+cfg.delay<=44 and limit==(224 if k=='X' else 440)
        return length(p,k,i,j)*54+8
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entry['T'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            flow_check(p,b[k],b[r],v[k]['vs_'+r],cfg)
        lost(p,b['T'],b['X'],v['T']['lost'])
        for a,z in zip(b['T'],b['U']):
            assert all(a[n]==z[n] for n in ('day','j','buy','q','debit','o','guard'))
            if a['q']:
                assert z['sell']//54==4 and a['sell']//54==(8 if a['nday']<0 else 4)
                from audit import amount,integer
                def proceeds(r):
                    gross=amount(r['x'],int(r['q']),-cfg.bp)
                    return integer(gross)-integer(gross/2000)
                assert a['net']-z['net']==proceeds(a)-proceeds(z)
        for k in BOOKS:
            check(p,k,b,v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
                if cfg==Scenario():
                    omissions(p,b[k],b['T'],v[k])
        if cfg==Scenario():
            y=b['T']
            for field in ('day','j','buy','at_buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x','nday','at_renewal','effective_date'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def lost(p,t,x,extra):
    sums={k:np.zeros((2,3),np.int64) for k in ('edge','refusal','sold','busy')}
    for r in x:
        d=int(r['day'])
        prior=t[(t['j']==r['j'])&(t['day']<=d)]
        if len(prior) and prior[-1]['day']==d:
            continue
        if d>=len(p.days)-8:
            label='edge'
        else:
            y=prior[-1]
            assert d<=y['release']
            label='busy' if y['day']+y['sell']//54>=d else ('sold' if y['q'] else 'refusal')
        sums[label][int(d>=p.split)]+=[1,bool(r['q']),r['net']]
    for key,v in sums.items():
        for col,row in enumerate(('n','filled','net')):
            assert np.array_equal(v[:,col]/(100 if col==2 else 1),extra[key][row])


def omissions(p,x,t,v):
    def totals(rows):
        value=np.zeros(2,np.int64)
        excluded={k:np.zeros_like(value) for k in EXCLUDE}
        for r in rows[rows['q']>0]:
            d,j=int(r['day']),int(r['j'])
            e=p.sched[p.first+d+4,0][-1]
            for a,pay in enumerate([r['net']-r['next_net'],*r['future_net']],start=d):
                idx=int(a>=p.split)
                value[idx]+=pay
                if e:
                    excluded['issue'+str(e)][idx]+=pay
                excluded['stock'+str(j)][idx]+=pay
        return {k:value-m for k,m in excluded.items()}
    lhs,rhs=totals(x),totals(t)
    for k in EXCLUDE:
        assert np.array_equal(lhs[k]/100,v['omit'][k])
        assert np.array_equal((lhs[k]-rhs[k])/100,v['omit_delta'][k])


def check(p,key,b,v):
    t=b['T']
    x=b[key]
    lag=int(key in 'LMN')
    names=('updates','switches','eligible_issues')
    unique={name:[set(),set()] for name in names}
    bands={k:np.zeros((2,6),np.int64) for k in BANDS}
    changes=np.zeros((2,7),np.int64)
    cash=np.zeros(2)
    timing=np.zeros((3,2),int)
    delays=np.zeros((4,2),int)
    by_issue={}
    delayed=np.zeros(2,int)
    recovery={k:np.zeros(2,int) for k in ('early','after_limit','at_limit','missing_c1','not_recovered')}
    last={}
    for pos,r in enumerate(x):
        d,j=int(r['day']),int(r['j'])
        i=d+p.first
        side=int(d>=p.split)
        assert d>last.get(j,-1) and r['release']==d+(4 if key=='X' else 8)
        last[j]=r['release']
        assert r['at_buy']==p.sched[i,lag][0]
        if key=='X':
            assert not r['at_renewal'] and r['nday']==-1
            continue
        old=t[pos]
        assert all(r[h]==old[h] for h in ('day','j','buy','q','o','posted','debit','guard'))
        n=event(p,i,j) if r['q'] else -1
        assert r['nday']==(-1 if n==-1 else n-p.first)
        ok=bool(r['q'] and n<0)
        code,a,z,left,_=p.sched[i+4,lag]
        assert r['at_renewal']==(code if ok else 0)
        day=p.calendar[i+4].date()
        assert r['effective_date']==(day.toordinal()+left if ok and code else 0)
        if ok and key=='T':
            timing[:,side]+=[1,int(day.year!=p.calendar[i].year),d<p.split<=d+4]
            delays[2*int(b['U'][pos]['sell']>224)+int(old['sell']>440),side]+=1
        if key not in 'ABCLMN':
            continue
        label='refused' if not r['q'] else 'N' if n>=0 else p.labels[i+4,lag]
        if ok and code:
            unique['updates'][side].add(code)
            if a+z:
                label='far' if left>=7 else 'known' if code==r['at_buy'] else 'fresh'
        changed=r['sell']!=old['sell']
        if label in ('known','fresh'):
            unique['eligible_issues'][side].add(code)
            if changed:
                unique['switches'][side].add(code)
            claim=by_issue.setdefault(str(code),np.zeros((2,4),np.int64))
            claim[side]+=[1,changed,r['net']-old['net'],abs(r['net']-old['net'])]
            delayed[side]+=int(r['sell']%54>8)
            mark=int(r['effective_date'])
            if key in 'CN':
                before=[z for z in range(i+5,i+8) if p.calendar[z].toordinal()>=mark]
                if r['sell']//54<8:
                    tag='early'
                elif mark>p.calendar[i+8].toordinal():
                    tag='after_limit'
                elif mark>p.calendar[i+7].toordinal():
                    tag='at_limit'
                elif all(np.isfinite(p.close[z,j,1]) for z in before):
                    tag='not_recovered'
                else:
                    tag='missing_c1'
                recovery[tag][side]+=1
            crossed=p.calendar[i+int(old['sell'])//54].date().toordinal()>=mark
            avoided=p.calendar[i+int(r['sell'])//54].date().toordinal()<mark
            changes[side]+=[1,r['net'],min(0,int(r['net']))-min(0,int(old['net'])),crossed,
                           crossed and avoided,(r['net']-old['net']) if crossed else 0,changed]
        else:
            assert not changed and r['net']==old['net']
        cash[side]+=(r['net']-old['net'])/100
        for night in range(int(r['sell'])//54+1,int(old['sell'])//54+1):
            cash[side]+=p.rf[d+night]*r['debit']/100
        bands[label][side]+=[1,ok,old['net'],r['net'],r['q']>0,changed]
    if key=='T':
        assert np.array_equal(timing,[v[k] for k in ('renewals','next_year','next_half')])
        assert np.array_equal(delays,v['delays'])
    if key not in 'ABCLMN':
        return
    for k,buckets in unique.items():
        assert list(map(len,buckets))==v[k]
    for name,q in bands.items():
        for i,col in enumerate(('n','eligible','net','own','filled','changed')):
            assert np.array_equal(q[:,i]/(100 if i in (2,3) else 1),v['bands'][name][col])
    assert np.array_equal(changes[:,6],v['change_days'])
    assert set(by_issue)==set(v['by_issue']) and np.array_equal(delayed,v['delayed_sale'])
    for stamp,rows in by_issue.items():
        for col,name in enumerate(('n','changes','delta','absdelta')):
            assert np.array_equal(rows[:,col]/(100 if col>1 else 1),v['by_issue'][stamp][name])
    if key in 'CN':
        assert all(np.array_equal(a,v['recovery'][name]) for name,a in recovery.items())
    if lag:
        return
    for i,k in enumerate(('valid_count','own_available','risk','crossed','avoided')):
        assert np.array_equal(changes[:,i]/(100 if i in (1,2) else 1),v[k])
    assert np.allclose(cash,v['carry'],atol=1.e-6,rtol=0)
    assert [r[5]/100 if r[3] else None for r in changes]==v['cross']
