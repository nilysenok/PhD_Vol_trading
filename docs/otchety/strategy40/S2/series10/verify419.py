"""Independent monthly ranking, lagged slopes, full trade masks and against-peer returns."""
import json
from datetime import timedelta
from statistics import median
from math import log,isfinite
import numpy as np
from k12dev import NAMES
from book import Scenario
from series04.verify import settled
from series05.verify import split_replay
from series07.verify_wait import base,protect
from series07.verify_final import flow_check
from .listings import BOOKS419 as BOOKS,PAIRS419 as CONTRASTS,BANDS419 as BANDS
from .screen import opportunity
from .models import describe
from .verify418 import estimate,reconstruct,old_x,delay_proof


def monthly(p,i):
    end=p.calendar[i].date().replace(day=1)
    start=(end-timedelta(days=1)).replace(day=1)
    rows=[t for t in range(i) if start<=p.calendar[t].date()<end]
    leader={}
    amounts={}
    for sector in ('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM'):
        group=[NAMES.index(key) for key in sector.split()]
        for j in group:
            y=[np.nansum(p.close[t,j]*p.volume[t,j]) for t in rows if np.isfinite(p.close[t,j]).any()]
            if len(y)>=10:
                amounts[j]=median(y)
        if all(j in amounts for j in group):
            k=sorted(group,key=lambda a:(-amounts[a],a))[0]
            for j in group:
                leader[j]=k
    answer={}
    for j,k in leader.items():
        if amounts[k]<=amounts[j]:
            continue
        outside=set(leader.values())-{k}
        choices=[v for v in outside if amounts[v]>amounts[j]]
        if choices:
            w=sorted(choices,key=lambda a:(abs(log(amounts[k])-log(amounts[a])),a))[0]
            answer[j]=(k,w,log(amounts[k]/amounts[j]),log(amounts[w]/amounts[j]))
    return answer


def pair_at(p,month,i,j,h):
    if j not in month:
        return None
    a,b,u,v=month[j]
    if not all(isfinite(p.close[i,t,s]) for t in (a,b) for s in range(h-3,h)):
        return None
    return a,b,log(p.close[i,a,h-1]/p.open[i,a,h-3]),log(p.close[i,b,h-1]/p.open[i,b,h-3]),u,v


def inputs(p,i,j,pair,lag):
    stock=estimate(p,i,j,lag)[-1]
    add=(0.,)*5 if not pair else (1.,*pair[2:])
    old=stock+add
    if not pair:
        return old,(0.,)*4,'unpaired',None
    if i not in p.updates[lag]:
        return old,(0.,)*4,'no_update',None
    a,b=[estimate(p,i,k,lag)[-1] for k in pair[:2]]
    if not all(y[0] for y in (stock,a,b)):
        return old,(0.,)*4,'no_beta',None
    j0,a0,b0=[round(float(row[3]),10) for row in (stock,a,b)]
    if a0<0 and a0<j0:
        state='heavy_down' if pair[2]<0 else 'heavy_up'
    else:
        state='own' if j0<0 and j0<a0 else 'other'
    return old,(1.,a[2],a[3],a[3]-stock[3]),state,(j0,a0,b0)


def analyze(p,folder):
    p.raw=base(p)
    p.answers={}
    p.peers={}
    cache={}
    for i,j in zip(*np.where(p.raw[0])):
        key=p.calendar[i].strftime('%Y-%m')
        if key not in cache:
            cache[key]=monthly(p,i)
        peer=p.peers[i,j]=pair_at(p,cache[key],i,j,p.raw[1][i,j])
        for lag in (0,1):
            p.answers[i,j,lag]=inputs(p,i,j,peer,lag)
    with np.load(folder/'opportunities.npz') as data:
        book,x,z=data['T'],data['x'],data['z']
    expected=np.column_stack(np.where(p.raw[0][p.first:]))
    assert np.array_equal(expected,np.column_stack([book['day'],book['j']]))
    assert x.shape[:2]==z.shape[:2]==(2,len(book))
    report=json.loads((folder/'screen.json').read_text())
    available={(p.days[int(r['day'])].date(),NAMES[int(r['j'])]) for r,a,b in zip(book,*z)
               if a[0]==1 and b[0]==1}
    for lag,timing in enumerate(('t','late')):
        rows=[]
        for r,v,u in zip(book,x[lag],z[lag]):
            i,j=p.first+int(r['day']),int(r['j'])
            hour=int(p.raw[1][i,j])
            assert hour==r['buy']
            old,new,state,_=p.answers[i,j,lag]
            assert np.allclose(old_x(p,i,j,hour)+old,v,rtol=1e-10,atol=1e-11)
            assert np.allclose(new,u,rtol=1e-10,atol=1e-11)
            row=opportunity(p,r,tuple(v),tuple(u))
            from dataclasses import replace
            rows.append(replace(row,z_at=row.x_at))
        summary,predictions=describe(rows,available)
        forecasts=json.loads((folder/(timing+'.json')).read_text())
        assert [list(row) for row in predictions]==forecasts
        assert report['comparisons'][timing]==summary
    expected_ok=all(t[part] is not None and
        all(t[part][k]['net']>0 and t[part][k]['new_mse']<t[part][k]['base_mse'] for k in ('IX','JQ'))
        for t in report['comparisons'].values() for part in ('pre','post'))
    assert report['ok']==expected_ok
    p.screen_book=book
    p.screen_ok=expected_ok


def verify419(p,sig):
    def choice(key,i,j,h):
        pair=p.peers[i,j]
        g=p.answers[i,j,int(key in 'LMN')][3]
        if key=='U' and pair:
            return h,pair[2]<0
        if not g:
            return h,True
        outside=int(key in 'WXY')
        heavy=g[1+outside]<0 and g[1+outside]<g[0]
        if key in 'ALW':
            return h,heavy and pair[2+outside]<0
        return h,key not in 'BMX' or not heavy
    entry=protect(p,sig,p.raw,BOOKS,choice,{})
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert limit==224
        pair=p.peers[i,j]
        g=p.answers[i,j,int(k=='N')][3]
        if k not in 'CVNY' or pair is None:
            return limit
        outside=int(k=='Y')
        a=pair[outside]
        if k!='V' and (not g or g[0]>=0 or g[0]>=g[1+outside]):
            return limit
        h=int(p.raw[1][i,j])
        assert h+cfg.delay<h+5 and q>0
        if p.close[i,a,h-1]>=p.open[i,a,h-3]:
            return limit
        if p.close[i,a,h+5]>=p.open[i,a,h-3] and p.close[i,j,h+5]<p.open[i,j,h-3]:
            return 62
        return limit
    p.expected=expected
    p.payouts={}
    cfg=Scenario()
    wallet=np.minimum(cfg.reserve,settled(p.screen_book,cfg,len(p.days)))
    split_replay(p,sig,p.screen_book,'T',cfg,entry['T'],wallet)
    def prove(b,v,cfg):
        for k,r in CONTRASTS:
            flow_check(p,b[k],b[r],v[k]['vs_'+r],cfg)
        for k in 'ABCLMNWXY':
            compare_bands(p,k,b[k],b['T'],v[k])
            if k in 'ABC':
                assert v[k]['screen_ok']==p.screen_ok
        if cfg==Scenario():
            y=b['T']
            for field in ('day','j','buy'):
                assert np.array_equal(y[field],p.screen_book[field])
            common=(y['q']>0)&(p.screen_book['q']>0)
            for field in ('guard','o','sell','x'):
                assert np.array_equal(y[field][common],p.screen_book[field][common])
    p.prove_pairs=prove
    return entry


def compare_bands(p,key,x,y,t):
    lag=int(key in 'LMN')
    dates=[set(),set()]
    changed=[set(),set()]
    tracked=np.zeros((2,2),int)
    movement=np.zeros((2,2))
    fields='n eligible net common shares moved term size added extra lost missed'.split()
    counts={label:{f:[0,0] for f in fields} for label in BANDS}
    for a,b in zip(x,y):
        d,j=int(a['day']),int(a['j'])
        i=d+p.first
        half=int(d>=p.split)
        state=p.answers[i,j,lag][2]
        if state in BANDS[:3]:
            assert np.array_equal(a,b)
        elif a['q']:
            tracked[half,0]+=1
            leader=p.peers[i,j][0]
            before=p.open[i,leader,int(a['buy'])]
            after=p.open[i+int(a['sell'])//54,leader,int(a['sell'])%54]
            if isfinite(before) and isfinite(after):
                tracked[half,1]+=1
                movement[half]+=[a['net'],a['net']-(after-before)*a['debit']/before]
        if b['q'] and state in BANDS[3:]:
            day=p.updates[lag][i][0]
            dates[half].add(day)
            if b['sell']!=a['sell']:
                changed[half].add(day)
        both=a['q']>0
        assert not both or (a['q']==b['q'] and a['o']==b['o'])
        row=[1,b['q']>0,b['net'],both,a['q'],both and a['sell']!=b['sell'],
             a['net']-b['net'] if both else 0,0,0,0,not both and b['q']>0,b['net'] if not both else 0]
        for f,value in zip(fields,row):
            counts[state][f][half]+=int(value)
    for label,record in counts.items():
        for f,pair in record.items():
            factor=100 if f in ('net','term','size','extra','missed') else 1
            assert np.array_equal([v/factor for v in pair],t['bands'][label][f])
    assert list(map(len,dates))==t['updates'] and list(map(len,changed))==t['switches']
    if key in 'ABC':
        assert np.array_equal(t['observed'],tracked)
        for col,name in enumerate(('own_common','over_leader')):
            assert np.allclose(movement[:,col]/100,t[name],atol=1e-6,rtol=0)
