"""Annual schedules as known at local decision times, including missing local trading days."""
from datetime import timedelta
from unittest.mock import patch
import numpy as np
from flow7 import admit7,digest
from calendar7 import project,group,continuity,verify_base
import metals7,screen7,predictions7
import stable_observed


def projection(view,dates,lag):
    assert lag in (0,1)
    # annual coverage, end, start, weekday, day of month, first available morning after an end
    result=np.zeros((len(dates),6),dtype=int)
    last=()
    for i,day in enumerate(dates):
        if i<lag or dates[i-lag]<admit7.clock.FIRST:
            continue
        asof=dates[i-lag]
        result[i,3:5]=day.weekday(),day.day
        rows=view(asof)
        assert all(pub+timedelta(days=2)<=asof and pub<start and
                   start.year==end.year and (end-start).days==1 for pub,start,end in rows)
        plan=[row for row in rows if row[2].year==day.year]
        if plan:
            assert len(plan)==8 and len({pub for pub,_,_ in plan})==1
            assert len(set(t for _,a,b in plan for t in (a,b)))==16
            result[i,:3]=1,any(day==b for _,a,b in plan),any(day==a for _,a,b in plan)
        if last:
            result[i,5]=any(dates[i-1]<=b<day for _,a,b in last)
        last=plan
    return result


def predict(train,test,penalty,quadratic):
    a,b=[np.asarray([bool(r.x[-1]) for r in rows]) for rows in (train,test)]
    scores,counts=stable_observed.predict(train,test,a,b,penalty=penalty,quadratic=quadratic)
    metals7.exact(scores,~b)
    return scores,counts


def tracing(log):
    def measure(train,test,penalty,quadratic):
        days=len({r.day for r in train})
        assert days>=63 and len(train)>=128
        known=[r for r in train if r.x[-1]]
        models,counts=predict(train,test,penalty,quadratic)
        log.append(dict(month=str(test[0].day)[:7],rows=len(train),dates=days,
                  known=len(known),known_dates=len({r.day for r in known}),
                  endings=len({r.day for r in known if r.z[0]}),columns=counts,
                  peak=max(float(np.max(np.abs(v))) for v in models.values())))
        return models,counts
    return measure


def before(n,folder,view,dates,d,base):
    normal=projection(view,dates,0)
    late=projection(view,dates,1) if n==321 else normal
    stats=continuity(dates,normal,late)
    for label,feed in (('normal',normal),('late',late)):
        stats[label].update(start=feed[:,2].sum(),after=feed[:,5].sum())
        assert not stats[label]['inside_unknown'] and max(feed[:,[1,2,5]].sum(0))<=56
    evidence=dict(coverage=stats if n==321 else stats['normal'],family='fomc')
    if n==321:
        path=folder/'federal.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,days=list(map(str,dates)),normal=normal,late=late)
        evidence.update(federal=digest(path),screens={})
        for label,feed in (('normal',normal),('late',late)):
            flags=np.zeros((len(dates),5))
            flags[:,0]=feed[:,0]
            rows,coverage,unresolved,prior=screen7.panel(d,base,dates,flags)
            scored=project(rows,dates,feed)
            target=folder/(label+'.npz')
            log=[]
            with patch.object(predictions7.c,'_predict',tracing(log)):
                results=predictions7.measure(scored,target,prior)
            evidence['screens'][label]=dict(stats=coverage,training=log,unresolved=unresolved,results=results,sha=digest(target))
    normal.setflags(write=False)
    return dict(evidence=evidence,features=dict(fomc=normal))


def verify(first,data,folder,table):
    text=verify_base(first,data,folder,table)
    if first['number']!=321:
        return text
    info=data['evidence']
    assert digest(folder/'federal.npz')==info['federal']
    out=[]
    with np.load(folder/'federal.npz',allow_pickle=False) as cal:
        saved={}
        for label in ('normal','late'):
            month=info['screens'][label]['training']
            if month:
                assert min(r['dates'] for r in month)>=63 and min(r['rows'] for r in month)>=128
                text+=f"\n\nОбучение {label}. Первое окно {month[0]}, окон {len(month)}, наибольший модуль прогноза {max(r['peak'] for r in month):.8g}."
            with np.load(folder/(label+'.npz'),allow_pickle=False) as z:
                for k in ('days','tickers','net','paid','before','gross'):
                    np.testing.assert_array_equal(saved.setdefault(k,z[k]),z[k])
                idx=np.searchsorted(cal['days'],z['days'])
                np.testing.assert_array_equal(cal['days'][idx],z['days'])
                f=cal[label][idx]
                known,event,start=f[:,:3].astype(bool).T
                ordinary=known&~event&~start
                same=np.isin(f[:,3],[2,3])
                sets=[('окончание',event),('начало',start),('ср и чт',same&ordinary),
                      ('прочие',~same&ordinary),('неизвестно',~known)]
                assert (np.sum([mask for _,mask in sets],axis=0)==1).all()
                np.testing.assert_array_equal(z['available'],known)
                metals7.exact(dict(zip(predictions7.MODELS,z['forecast'].T)),~known)
                annual=np.array([d<'2019' for d in z['days']])
                if label=='normal':
                    original=known,event
                for part,take in [('first',annual),('second',~annual)]:
                    for sub,m in sets+[('все известные',known)]:
                        out.append([label,part,sub,*group(z,take&m)])
                    if take.any():
                        rec=info['screens'][label]['results']['parts'][part][4]
                        if (take&known).any():
                            assert abs(group(z,take&known)[7]-rec['net_delta'])<.000051
                        else:
                            assert rec['net_delta']==0
        text+=('\n\nНа общих возможностях обеих подач A известна в '
               f'{(original[0]&known).sum()} строках, меняется в {(original[0]!=known).sum()}, '
               f'Z меняется в {(original[1]!=event).sum()}.')
    return text+'\n\n'+table(['Срок','Часть','Даты','Строки','Дней','Снижение MSE','Смен',
                  'Общих потерь','До входа','Δ вал.','Δ чист.','Оплат QRES','б.п. на оплату'],out)
