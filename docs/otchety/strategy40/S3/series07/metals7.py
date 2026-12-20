"""Two matched calendars of four conditional innovations beyond currency and age."""
from collections import Counter
from dataclasses import replace
from math import log
from pathlib import Path
from unittest.mock import patch
import numpy as np
from flow7 import admit7,digest
import screen7,predictions7,review7
import observed

check_usd=review7.verify


def path():
    return Path(observed.__file__).resolve()


def projection(view,dates):
    # A, USD, delta log USD, age, interval, USD direction,
    # four ruble signs, four cross-product signs, four log differences.
    a=np.zeros((len(dates),18))
    counts=Counter()
    last=None
    for i,day in enumerate(dates):
        if day<admit7.clock.FIRST:
            continue
        pair=view(day,n=2)
        if not pair:
            counts['missing']+=1
            continue
        (p,u,*left),(q,v,*right)=pair
        assert p<q<day and len(left)==len(right)==4
        if q==last:
            counts['repeat']+=1
            continue
        last=q
        if (day-q).days>4 or (q-p).days>4:
            counts['old']+=1
            continue
        counts['pair']+=1
        a[i,:6]=[1,float(v),log(float(v/u)),(day-q).days,(q-p).days,(v>u)-(v<u)]
        for k,(b,c) in enumerate(zip(left,right)):
            x,y=c*u,b*v
            a[i,k+6]=(c>b)-(c<b)
            a[i,k+10]=(x>y)-(x<y)
            a[i,k+14]=log(float(x/y))
    return a,dict(counts)


def delayed(data,dates):
    old=np.vstack((np.zeros((1,18)),data[:-1]))
    for i in np.flatnonzero(old[:,0]):
        old[i,3]+=(dates[i]-dates[i-1]).days
    return old


def predict(train,test,penalty,quadratic):
    a,b=[np.asarray([bool(r.x[-1]) for r in rows]) for rows in (train,test)]
    scores,counts=observed.predict(train,test,a,b,penalty=penalty,quadratic=quadratic)
    exact(scores,~b)
    return scores,counts


def exact(scores,missing):
    for i,j in ((1,0),(2,0),(4,3)):
        u,v=(scores[predictions7.MODELS[k]] for k in (i,j))
        np.testing.assert_array_equal(u[missing],v[missing])


def project(rows,dates,feed):
    index={t:i for i,t in enumerate(dates)}
    output=[]
    for row in rows:
        day=feed[index[row.day]]
        assert row.x[-1]==day[0] and (day[0]==1 or not day.any())
        x=row.x[:-1]+tuple(day[1:5])+(float(day[0]),)
        output.append(replace(row,x=x,z=tuple(day[14:18])))
    return output


def before(n,folder,view,dates,d,base):
    data,counts=projection(view,dates)
    evidence=dict(coverage=counts,family='metals')
    if n==314:
        screens={}
        for label,feed in (('normal',data),('late',delayed(data,dates))):
            rows,stats,unresolved,prior=screen7.panel(d,base,dates,feed)
            scored=project(rows,dates,feed)
            target=folder/(label+'.npz')
            with patch.object(predictions7.c,'_predict',predict):
                results=predictions7.measure(scored,target,prior)
            screens[label]=dict(stats=stats,unresolved=unresolved,results=results,sha=digest(target))
        evidence['screens']=screens
    data.setflags(write=False)
    return dict(evidence=evidence,features=dict(metals=data))


def verify(first,data,folder,table):
    text=check_usd(first,data,folder,table)
    if first['number']!=314:
        return text
    values=[]
    base=None
    for name in ('normal','late'):
        case=data['evidence']['screens'][name]
        with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
            fields=('days','tickers','net','paid','before','gross')
            if base is None:
                base={k:z[k] for k in (*fields,'available')}
            for k in fields:
                np.testing.assert_array_equal(base[k],z[k])
            valid=z['available']
            score=dict(zip(predictions7.MODELS,z['forecast'].T))
            exact(score,~valid)
            assert valid.dtype==bool
            years=np.array([v[:4] for v in z['days']])
            for half,keep in [('first',years<'2019'),('second',years>='2019')]:
                for flag in (1,0):
                    use=keep&(valid==flag)
                    if not use.any():
                        continue
                    part=case['results']['available'][half+str(flag)][4]
                    pred=z['forecast'][use]
                    extra=(pred[:,4]>.1)&z['paid'][use]
                    old=(pred[:,3]>.1)&z['paid'][use]
                    diff=(extra.astype(int)-old)*z['net'][use]
                    assert abs(diff.sum()-part['net_delta'])<1e-8
                    assert (extra!=old).sum()==part['fills_changed']
                    if not flag:
                        assert not diff.any() and part['base_mse']==part['new_mse']
                    else:
                        full=case['results']['parts'][half][4]
                        assert abs(full['net_delta']-part['net_delta'])<1e-8
                    values.append([name,half,flag,part['n'],part['days'],
                         (valid[use]!=base['available'][use]).sum(),round(part['base_mse']-part['new_mse'],7),
                         part['fills_changed'],round(part['before'],4),round(part['net_delta'],4)])
    return text+'\n\n'+table(['Подача','Часть','A','Строки','Даты','Смена A к обычной',
                           'Снижение MSE','Смена оплат','До входа','Прирост QRES к Q'],values)
