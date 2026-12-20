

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
