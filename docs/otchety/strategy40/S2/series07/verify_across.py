"""Independent original-day matching, final sales and all quantity decisions."""
from fractions import Fraction
import numpy as np
from .verify_wait import base,confirm as same_date


def confirm(p,x,y,v,cfg):
    same_date(p,x,y,dict(v,paired_raw=v["shared"]),cfg)


def align(p,rows):
    data=rows[np.argsort(17*rows['trigger_day']+rows['j'],kind='stable')].copy()
    for r in data:
        if r['q']:
            r['buy']+=54*(int(r['day'])-int(r['trigger_day']))
            r['sell']+=54*(int(r['day'])-int(r['trigger_day']))
            assert 224<=r['sell']<=268
        r['day']=r['trigger_day']
    return data


def relative(p,x,y,v):
    counts=[0,0]
    cash=[0.,0.]
    paid=np.zeros((2,2))
    sums=np.zeros((2,2))
    for a,b in zip(x,y):
        assert (a['trigger_day'],a['j'])==(b['trigger_day'],b['j'])
        t=int(a['trigger_day']>=p.split)
        moves=[]
        for n,r in enumerate((a,b)):
            if not r['q']:
                continue
            entry=p.market[p.first+r['day'],r['buy'],0]
            sale=p.market[p.first+r['trigger_day']+4,r['sell']%54,0]
            if np.isfinite(entry+sale):
                value=r['net']-r['debit']*(sale-entry)/entry
                paid[t,n]+=r['debit']
                sums[t,n]+=value
                moves.append(value/r['debit'])
        if len(moves)==2:
            cash[t]+=(moves[0]-moves[1])*min(a['debit'],b['debit'])/100
            counts[t]+=1
    assert counts==v['paired'] and np.allclose(v['equal'],cash,atol=1.e-6,rtol=0)
    scaled=[(u/max(1,a)-w/max(1,b))*min(a,b)/100 for (u,w),(a,b) in zip(sums,paid)]
    assert np.allclose(v['scaled'],scaled,atol=1.e-6,rtol=0)


def verify(p,sig,keys,when,refs):
    active,h,vals=base(p)
    entry,origin={},{}
    for k in keys:
        d=origin[k]=np.full(active.shape,-1,int)
        slot=np.full(active.shape,2)
        accepted=np.zeros_like(active)
        limit=np.full(active.shape,224)
        values=[np.full(active.shape,np.nan) for _ in range(3)]
        for i,j in zip(*np.where(active)):
            shift,e,permit=when(k,i,j,h[i,j])
            dest=i+int(shift)
            assert shift in (0,1,2) and 1<=e<=51 and d[dest,j]==-1
            d[dest,j]=i-p.first
            slot[dest,j]=e
            accepted[dest,j]=permit and (k=='D' or np.isfinite(p.close[dest,j,e-1]))
            limit[dest,j]=54*(i+4-dest)+8
            for y,x in zip(values,vals):
                y[dest,j]=x[i,j]
        entry[k]=slot[p.first:]
        for name,x in zip(('trigger_day','signal','accept','anchor'),(d,d>=0,accepted,limit)):
            assert np.array_equal(sig[k+name],x[p.first:])
        for name,y in zip(('reference','shock','scale'),values):
            assert np.allclose(y[p.first:],sig[k+name],rtol=0,atol=1.e-12,equal_nan=True)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
    def submitted(row,key,i,j,k,money,lot,cfg):
        e=entry[key][i-p.first,j]
        assert e+cfg.delay==k and 1<=e<=51
        cap=Fraction(str(p.close[i,j,e-1]))*201/200
        q=lot*(money//(cap*lot*Fraction(10000+cfg.bp,10000)))
        assert float(cap)==row['guard'] and q==row['posted']
        o=p.open[i,j,k]
        reason=('sub_lot' if not q else 'no_open' if not np.isfinite(o)
                else 'guard' if Fraction(str(o))>cap else '')
        if reason:
            assert row['status']==reason
            return None
        assert row['route']=='market'
        return o,q
    p.submitted=submitted
    def prove(b,v,cfg):
        ordered={k:y[np.argsort(y['trigger_day']*17+y['j'])] for k,y in b.items()}
        for k,r in ordered.items():
            years=[0,0,0]
            halves=[0,0,0]
            for a,c in zip(r,ordered['U']):
                m,z,j=int(a['day']),int(a['trigger_day']),a['j']
                assert origin[k][m+p.first,j]==z
                assert (z,j)==(c['trigger_day'],c['j'])
                if a['q']:
                    assert m+int(a['sell'])//54==z+4 and a['due']==54*(4+z-m)+8
                for l,flag in enumerate((True,a['q'],a['q'] and c['q'])):
                    if flag:
                        years[l]+=int(p.days[m].year!=p.days[z].year)
                        halves[l]+=int((m<p.split)!=(z<p.split))
            assert years==v[k]['years'] and halves==v[k]['halves_crossed']
            a=r if k=='D' else r[np.isin(r['status'],['filter','no_budget'])]
            assert not a['posted'].any() and not a['guard'].any()
        for k,ref in refs.items():
            for control,z in ((ref,v[k]),('T',v[k]['original'])):
                confirm(p,align(p,b[k]),align(p,b[control]),z,cfg)
                relative(p,ordered[k],ordered[control],z)
        confirm(p,align(p,b['T']),align(p,b['D']),v['T'],cfg)
    p.prove_pairs=prove
    return entry


def verify307(p,sig):
    def when(k,i,j,h):
        return int(k in 'ABC'),dict(A=1,B=2,C=8,D=h,T=h,U=46)[k],True
    return verify(p,sig,'ABCDTU',when,dict.fromkeys('ABC','U'))


def against_morning(p,sig,when,keys='ABCDTUV'):
    entry=verify(p,sig,keys,when,dict.fromkeys('ABC','V'))
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        y=b['V'][np.argsort(b['V']['trigger_day']*17+b['V']['j'])]
        u=b['U'][np.argsort(b['U']['trigger_day']*17+b['U']['j'])]
        for k in 'ABCV':
            x=b[k][np.argsort(b[k]['trigger_day']*17+b[k]['j'])]
            confirm(p,align(p,x),align(p,u),v[k]['evening'],cfg)
            relative(p,x,u,v[k]['evening'])
            counts=[0,0,0]
            dates=[0,0,0]
            for a,r in zip(x,y):
                assert a['trigger_day']==r['trigger_day'] and a['j']==r['j']
                i,z=a['day'],a['trigger_day']
                for l,t in enumerate((True,a['q'],a['q'] and r['q'])):
                    if t:
                        counts[l]+=int(p.days[i].year!=p.days[z].year)
                        dates[l]+=int((i<p.split)!=(z<p.split))
            assert v[k]['to_morning']==dict(years=counts,halves_crossed=dates)
    p.prove_pairs=prove
    return entry


def verify308(p,sig):
    from series03.verify_orders import up
    n=up(p)[2]
    def when(k,i,j,h):
        if k in 'DT':
            return 0,h,True
        if k=='U':
            return 0,46,True
        if k=='V':
            return 1,2,True
        if k=='C':
            return 1,2,p.close[i+1,j,1]<p.close[i+1,j,0]
        prev,now=p.close[i-1:i+1,j,45]
        ok=np.isfinite(prev+now)
        if k=='A':
            return (0,46,ok) if n[i,j] else (1,2,ok)
        a,b=p.market[i-1:i+1,45,3]
        if not (ok and np.isfinite(a+b)):
            return 0,46,False
        value=Fraction(str(now))/Fraction(str(prev))
        return (1,2,True) if value<min(1,Fraction(str(b))/Fraction(str(a))) else (0,46,True)
    return against_morning(p,sig,when)


def verify309(p,sig):
    def when(k,i,j,h):
        if k not in 'ABC':
            return int(k in 'VW'),dict(D=h,T=h,U=46,V=2,W=8)[k],True
        prev=p.close[i,j,45]
        morning=i+1
        g=p.close[morning,j,0]
        for e in range(2,9):
            c=p.close[morning,j,e-1]
            if k=='A' and g>prev>c:
                return 1,e,True
            if k=='B' and prev>g and c>=g:
                return 1,e,True
            if k=='C' and prev>p.open[morning,j,1]:
                a,b=p.market[i,45,3],p.market[morning,e-1,3]
                if p.market[morning,1,0]>a and np.isfinite(c+b):
                    if Fraction(str(c))/Fraction(str(prev))>=Fraction(str(b))/Fraction(str(a)):
                        return 1,e,True
        return 1,8,False
    entry=against_morning(p,sig,when,'ABCDTUVW')
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            confirm(p,align(p,b[k]),align(p,b['W']),v[k]['last'],cfg)
            relative(p,b[k],b['W'],v[k]['last'])
            times=[0]*7
            for r in b[k]:
                if r['q']:
                    times[r['buy']-cfg.delay-2]+=1
            assert times==v[k]['times']
    p.prove_pairs=prove
    return entry


def verify310(p,sig):
    def when(k,i,j,h):
        if k in 'ADTU':
            return int(k=='A'),46 if k=='U' else h,True
        if k=='V':
            return 1,2,True
        if k=='B':
            if not np.isfinite(p.close[i-1,j,45]+p.close[i,j,45]):
                return 1,2,False
            return (2 if p.close[i-1,j,45]>p.close[i,j,45] else 1),2,True
        g,f=p.close[i+1,j,:2]
        if not np.isfinite(g+f):
            return 1,2,False
        if f>g:
            return 1,2,True
        return 2,2,np.isfinite(p.close[i+2,j,0])
    entry=against_morning(p,sig,when)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        first={(r['day'],r['j']):r['q']>0 for r in b['T']}
        for k in 'ABCV':
            later=[0,0]
            dates=[0,0,0]
            years=[0,0,0]
            for r in b[k]:
                d,t=r['day'],r['trigger_day']
                if d==t+2:
                    later[0]+=1
                    later[1]+=int(r['q']>0)
                for l,flag in enumerate((True,r['q'],r['q'] and first[t,r['j']])):
                    if flag:
                        dates[l]+=int((d<p.split)!=(t<p.split))
                        years[l]+=int(p.days[d].year!=p.days[t].year)
            assert v[k]['later']==later
            assert v[k]['to_first']==dict(years=years,halves_crossed=dates)
    p.prove_pairs=prove
    return entry
