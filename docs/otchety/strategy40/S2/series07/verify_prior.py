

"""Independent check of ownership and actual settlement in each prior schedule."""
import json
import numpy as np
from k12dev import TEMP,HERE,sha
from book import SCENARIOS
from series05.verify_loss import previous
from .verify_late import pressure,check_origins
from .verify_evening import validate


def archived(cfg):
    name,=[k for k,v in SCENARIOS.items() if v==cfg]
    ref=json.loads((HERE/'series07'/'RESERVES329.json').read_text())
    out={}
    for folder,n,k in [('series06',297,'A'),('series07',316,'X'),('series07',317,'U')]:
        run=f'r{n}a'
        complete,=[r for r in map(json.loads,(HERE/folder/'journal.jsonl').read_text().splitlines())
                   if r['id']==run and r['state']=='COMPLETE']
        path=TEMP/run/(name+'.npz')
        assert sha(path)==complete['output'][path.name]==ref[k]['scenarios'][name]
        with np.load(path) as a:
            out[k]=a[k]
    return out


def before(book,key,d,j,delay):
    if key=='U':
        return -1
    matches=[]
    for r in book[(book['j']==j)&(book['day']<=d)&(book['day']>=d-4)]:
        day=int(r['day'])
        if key=='C':
            if (day,int(r['buy'])-delay)<(d,51):
                matches.append(day)
        elif r['q'] and (day,int(r['buy']))<(d,51):
            if key=='B' or (day+int(r['sell'])//54,int(r['sell'])%54)>=(d,51):
                matches.append(day)
    assert len(matches)<=1
    return matches[0] if matches else -1


def verify329(p,sig):
    raw=previous(p)&pressure(p,49,51)
    entries=validate(p,sig,dict.fromkeys('ABCUY',raw),51)
    old=p.prove_pairs
    records={}
    labels=dict(A='A',B='U',C='X',Y='X',U='X')
    def owner(k,d,j):
        cfg=p.scenario
        if cfg not in records:
            records.clear()
            records[cfg]=archived(cfg)
        return before(records[cfg][labels[k]],k,d,j,cfg.delay)
    p.check_weight=lambda k,d,j,prior:int(owner(k,d,j)<0)
    def prove(b,v,cfg):
        old(b,v,cfg)
        def dates(rows):
            active=np.zeros(sig['Usignal'].shape,bool)
            for x in rows:
                if x['q']:
                    active[x['day']:x['day']+1+x['sell']//54,x['j']]=True
            return active
        for k,r in b.items():
            external=records[cfg][labels[k]]
            t=v[k]
            assert t['common_dates']==(dates(r)&dates(external)).sum()
            check_origins(p,r,external,t)
            assert t['veto']==sum(r['source_day']>=0)
            amount=np.zeros((2,4),np.int64)
            for x,u in zip(r,b['U']):
                d,j=int(x['day']),int(x['j'])
                assert x['source_day']==owner(k,d,j)
                if x['source_day']<0:
                    assert x==u
                elif u['q']:
                    net=int(u['net'])
                    amount[int(d>=p.split)]+=[1,max(0,net),max(0,-net),0 if u['over_in'] or u['over_out'] else net]
            if k!='U':
                for field,col,factor in zip(('skip','lost','spared','gone'),amount.T,(1,100,100,100)):
                    assert np.array_equal(t[field],col/factor)
            if k=='Y':
                data=[]
                for x in (r,b['U']):
                    sums=np.zeros((2,2))
                    for a in x[x['q']>0]:
                        i=p.first+a['day']
                        left=p.market[i,a['buy'],0]
                        right=p.market[i+4,a['sell']%54,0]
                        if np.isfinite(left+right):
                            sums[int(a['day']>=p.split)]+=[a['net']-a['debit']*(right-left)/left,a['debit']]
                    data.append(sums)
                comp=[(a/max(1,t)-c/max(1,m))*min(t,m)/100 for (a,t),(c,m) in zip(*data)]
                assert np.allclose(t['comparison'],comp,atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entries


def prior_year(p,cfg):
    from fractions import Fraction
    name,=[k for k,v in SCENARIOS.items() if v==cfg]
    ref=json.loads((HERE/'series07'/'TRAIN330.json').read_text())
    def load(n,k,scenario=name):
        loc=TEMP/n/(scenario+'.npz')
        assert sha(loc)==ref[n][scenario]
        with np.load(loc) as data:
            return {(x['day'],x['j']):x for x in data[k] if x['q']}
    history={}
    for key,a,b in [('A',load('r298a','B'),load('r298a','T')),
                    ('B',load('r311a','U'),load('r311a','B')),
                    ('C',load('r298a','T','base'),load('r298a','T','late'))]:
        for d,j in a.keys()&b.keys():
            x,y=a[d,j],b[d,j]
            last=int(d)+int(x['sell'])//54
            yr=p.days[last].year
            if yr!=p.days[int(d)+int(y['sell'])//54].year:
                continue
            amount=int(x['net'])-int(y['net'])
            if key=='C':
                amount=int(200*Fraction(str(y['o']))>201*Fraction(str(x['o'])))
            history.setdefault((key,yr+1),[]).append((j,last,int(x['buy']),amount))
    return history


def cash330(p,x,y,t,paired=True):
    counts=[0,0]
    net=np.zeros(2)
    debit=np.zeros((2,2))
    sums=debit.copy()
    for a,b in zip(x,y):
        d=a['day']
        half=int(d>=p.split)
        moves=[]
        for i,r in enumerate((a,b)):
            if not r['q']:
                continue
            buy=p.market[p.first+d,r['buy'],0]
            sale=p.market[p.first+d+r['sell']//54,r['sell']%54,0]
            if np.isfinite(buy+sale):
                excess=r['net']-r['debit']*(sale-buy)/buy
                moves.append(excess/r['debit'])
                sums[half,i]+=excess
                debit[half,i]+=r['debit']
        if len(moves)==2:
            counts[half]+=1
            net[half]+=(moves[0]-moves[1])*min(a['debit'],b['debit'])/100
    assert np.allclose(t['equal' if paired else 'additional'],net,atol=1.e-6,rtol=0)
    if paired:
        assert counts==t['paired']
        if 'scaled' in t:
            scaled=[(a/max(1,u)-b/max(1,v))*min(u,v)/100 for (a,b),(u,v) in zip(sums,debit)]
            assert np.allclose(t['scaled'],scaled,atol=1.e-6,rtol=0)


def verify330(p,sig):
    from .verify_wait import base,protect,confirm
    from .verify_sales import compare
    from series04.verify_path import sectors
    src=base(p)
    entries=protect(p,sig,src,'ABCTUV',lambda k,i,j,h:(46 if k in 'BUV' else h,True),{})
    industry={j:i for i,g in enumerate(sectors()) for j in g}
    for k,e in entries.items():
        assert np.array_equal(e,sig[k+'entry'])
    histories={}
    enabled={}
    def reassign(k,b,cfg,funds,sig):
        if cfg not in histories:
            histories.clear()
            histories[cfg]=prior_year(p,cfg)
        slots=sig[k+'entry'].copy()
        accepted=sig[k+'accept'].copy()
        anchors=sig[k+'anchor'].copy()
        for x in b:
            d,j=x['day'],x['j']
            i=p.first+d
            h=int(src[1][i,j])
            old=histories[cfg].get((k,p.days[d].year),[])
            slot=int(slots[d,j])
            n=val=0
            active=True
            short=k=='V'
            if k=='A':
                rows=[m for t,_,_,m in old if industry.get(t)!=industry.get(j)]
                n,val=len(rows),sum(rows)
                if n>=20 and val>0:
                    slot=46
            if k=='B':
                by_date={}
                for _,date,_,m in old:
                    by_date[date]=by_date.get(date,0)+m
                n=len(old)
                val=sum(sorted(by_date.values(),reverse=True)[3:])
                short=n>=20 and val<=0
            if k=='C':
                left=h-(h-10)%6
                rows=[m for t,d0,s,m in old if j!=t and left<=s<left+6]
                n,val=len(rows),sum(rows)
                active=n<10 or val*5<n
            assert (x['training'],x['result'],x['effective'],x['slot'],x['short'])==(n,val,active,slot,short)
            enabled[k,d,j]=int(active)
            slots[d,j]=slot
            accepted[d,j]=np.isfinite(p.close[i,j,slot-1])
            anchors[d,j]=62 if short else 224
        entries[k]=slots
        update=dict(sig)
        update[k+'entry'],update[k+'accept'],update[k+'anchor']=slots,accepted,anchors
        return update,slots
    p.reschedule=reassign
    p.check_weight=lambda k,d,j,prior:enabled[k,d,j]
    def prove(b,v,cfg):
        for k,r in zip('ABC','TUT'):
            x,y=b[k],b[r]
            t=v[k]
            cash330(p,x,y,t)
            if k=='B':
                compare(p,x,y,t)
                compare(p,x,b['V'],t['alternate'])
            else:
                confirm(p,x,y,t,cfg)
                if k=='A':
                    confirm(p,x,b['U'],t['alternate'],cfg)
            actions=np.zeros(7,int)
            gains=np.zeros(7,np.int64)
            for a,c in zip(x,y):
                w=p.days[a['day']].year-2015
                gains[w]+=a['net']-c['net']
                actions[w]+=int(a['q']!=c['q'] or (a['q']>0 and (a['buy']!=c['buy'] or a['sell']!=c['sell'])))
            assert np.array_equal(gains/100,t['annual']) and np.array_equal(actions,t['actions'])
            assert np.array_equal(t['changes'],[actions[:4].sum(),actions[4:].sum()])
            assert abs((gains[2:].sum()-max(gains[2:]))/100-t['without'])<1.e-6
            if k in 'AB':
                z=b['U' if k=='A' else 'V']
                cash330(p,x,z,t,False)
                for other,w in zip((y,z),t['delta']):
                    diff=x['net']-other['net']
                    assert np.array_equal(w,[diff[x['day']<p.split].sum()/100,diff[x['day']>=p.split].sum()/100])
    p.prove_pairs=prove
    return entries


def verify331(p,sig):
    from .verify_wait import base,protect,confirm
    from .verify_sales import compare
    src=base(p)
    entries=protect(p,sig,src,'ABCT',lambda k,i,j,h:(h,True),{})
    cached={}
    enabled={}
    def reassign(k,b,cfg,funds,sig):
        if cfg not in cached:
            cached.clear()
            name,=[h for h,z in SCENARIOS.items() if z==cfg]
            path=TEMP/'r298a'/(name+'.npz')
            record,=[r for r in map(json.loads,(HERE/'series07'/'journal.jsonl').read_text().splitlines())
                     if r['state']=='COMPLETE' and r['id']=='r298a']
            assert sha(path)==record['output'][path.name]
            with np.load(path) as data:
                history=data['T']
            past={}
            for r in history:
                day=int(r['day'])
                past.setdefault(('B',r['j']),[]).append((day+4,0,r['j'],int(r['status']=='guard')))
                if r['q']:
                    end=day+int(r['sell'])//54,int(r['sell'])%54,int(r['j'])
                    hour=(int(r['buy'])-cfg.delay-10)//6
                    for a in range(hour-1,hour+2):
                        past.setdefault(('A',a),[]).append((*end,int(r['debit'])))
                    past.setdefault(('C',hour),[]).append((*end,int(r['over_out'])))
            cached[cfg]={key:sorted(value) for key,value in past.items()}
        slots=sig[k+'entry'].copy()
        assert np.array_equal(slots,np.where(sig[k+'signal'],src[1][p.first:],2))
        accepted=sig[k+'accept'].copy()
        anchors=sig[k+'anchor'].copy()
        from bisect import bisect_left
        for r in b:
            d,j=r['day'],r['j']
            h=int(slots[d,j])
            prior=cached[cfg].get((k,j if k=='B' else (h-10)//6),[])
            stop=bisect_left(prior,(d,))
            vals=[m[-1] for m in prior[max(0,stop-(3 if k=='C' else 5)):stop]]
            n,v=len(vals),sum(vals)
            short=k=='C' and n==3 and all(vals)
            active=not(k=='A' and n==5 and 40*v<cfg.reserve*cfg.fraction)
            slot=h+3 if k=='B' and n==5 and v>=2 else h
            assert (r['training'],r['result'],r['effective'],r['slot'],r['short'])==(n,v,active,slot,short)
            enabled[k,d,j]=int(active)
            slots[d,j]=slot
            accepted[d,j]=np.isfinite(p.close[p.first+d,j,slot-1])
            anchors[d,j]=62 if short else 224
        entries[k]=slots
        update=dict(sig)
        update[k+'entry'],update[k+'accept'],update[k+'anchor']=slots,accepted,anchors
        return update,slots
    p.reschedule=reassign
    p.check_weight=lambda k,d,j,prior:enabled[k,d,j]
    def prove(b,v,cfg):
        for k in 'ABC':
            t,x,y=v[k],b[k],b['T']
            cash330(p,x,y,t)
            if k=='C':
                compare(p,x,y,t)
            else:
                confirm(p,x,y,t,cfg)
            monthly=[0]*84
            change=[0,0]
            for a,r in zip(x,y):
                day=p.days[r['day']]
                monthly[(day.year-2015)*12+day.month-1]+=int(a['net']-r['net'])
                if a['q']!=r['q'] or (r['q'] and (a['buy']!=r['buy'] or a['sell']!=r['sell'])):
                    change[int(day.year>=2019)]+=1
            assert t['changes']==change
            assert t['annual']==[sum(monthly[i:i+12])/100 for i in range(0,84,12)]
            for side,(a,z) in enumerate(((0,48),(48,84))):
                best=max(monthly[a:z])
                assert t['peak_month'][side]==monthly.index(best,a,z)
                assert t['peak_net'][side]==best/100 and t['without'][side]==(sum(monthly[a:z])-best)/100
    p.prove_pairs=prove
    return entries
