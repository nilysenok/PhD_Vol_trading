"""Only the latest plan known through the decision day. No realized rate or reports."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from flow7 import admit7,digest
import metals7,screen7,predictions7,review7

verify_base = review7.verify


def projection(view,dates,lag):
    assert lag in (0,1)
    # available, scheduled on decision date, days ahead, decision weekday
    result=np.zeros((len(dates),4),dtype=int)
    for i,day in enumerate(dates):
        if i<lag or dates[i-lag]<admit7.clock.FIRST:
            continue
        asof=dates[i-lag]
        result[i,3]=day.weekday()
        events=view(asof)
        assert all(pub<asof and pub<due for pub,due in events)
        planned=[due for pub,due in events if due>=day]
        if planned:
            delta=(min(planned)-day).days
            result[i,:3]=[1,int(delta==0),delta]
    return result


def continuity(dates,normal,late):
    stats={}
    years=np.array([v.year for v in dates])
    for key,source in [('normal',normal),('late',late)]:
        valid=np.flatnonzero(source[:,0])
        holes=[]
        if len(valid):
            holes=[dates[i].isoformat() for i in range(valid[0],valid[-1]+1) if not source[i,0]]
        stats[key]=dict(known=source[:,0].sum(),sessions=source[:,1].sum(),
             inside_unknown=holes,first=str(dates[valid[0]]) if len(valid) else None,
             last=str(dates[valid[-1]]) if len(valid) else None,
             years={str(y):[int(source[years==y,j].sum()) for j in (0,1)]
                    for y in range(2015,2022)})
    stats.update(shared_known=(normal[:,0]*late[:,0]).sum(),
                 changed_known=(normal[:,0]!=late[:,0]).sum(),
                 changed_event=(normal[:,1]!=late[:,1]).sum())
    return stats


def project(rows,dates,feed):
    index={day:i for i,day in enumerate(dates)}
    output=[]
    for row in rows:
        day=feed[index[row.day]]
        assert row.x[-1]==day[0] and (day[0] or not day[1])
        week=tuple(float(row.day.weekday()==j) for j in range(1,7))
        x=row.x[:5]+week+(row.day.day,row.day.month,float(day[0]))
        output.append(replace(row,x=x,z=(float(day[1]),)))
    return output


def before(n,folder,view,dates,d,base):
    normal=projection(view,dates,0)
    late=projection(view,dates,1) if n==318 else normal
    stats=continuity(dates,normal,late)
    assert not stats['normal']['inside_unknown'] and stats['normal']['sessions']<=56
    evidence=dict(coverage=stats if n==318 else stats['normal'],family='cbr')
    if n==318:
        path=folder/'calendar.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,days=list(map(str,dates)),normal=normal,late=late)
        evidence.update(calendar=digest(path),screens={})
        for label,feed in (('normal',normal),('late',late)):
            flags=np.zeros((len(dates),5))
            flags[:,0]=feed[:,0]
            rows,coverage,unresolved,prior=screen7.panel(d,base,dates,flags)
            scored=project(rows,dates,feed)
            target=folder/(label+'.npz')
            with patch.object(predictions7.c,'_predict',metals7.predict):
                results=predictions7.measure(scored,target,prior)
            evidence['screens'][label]=dict(stats=coverage,unresolved=unresolved,results=results,sha=digest(target))
    normal.setflags(write=False)
    return dict(evidence=evidence,features=dict(schedule=normal))


def group(z,mask):
    if not mask.any():
        return [0,0]+['—']*8
    u,v=z['forecast'][mask,3:5].T
    y=z['gross'][mask]
    entered=(v>.1)&z['paid'][mask]
    old=(u>.1)&z['paid'][mask]
    diff=entered.astype(int)-old
    change=diff*z['net'][mask]
    new=z['net'][mask][entered]
    common=(old&entered&(z['net'][mask]<0)).sum()
    return [int(mask.sum()),len(set(z['days'][mask])),round(((y-u)**2-(y-v)**2).mean(),7),
            int((diff!=0).sum()),int(common),round((z['before'][mask]*diff).sum(),4),
            round((diff*y).sum(),4),round(change.sum(),4),int(entered.sum()),
            round(new.mean()*100,4) if len(new) else '—']


def verify(first,data,folder,table):
    text=verify_base(first,data,folder,table)
    if first['number']!=318:
        return text
    info=data['evidence']
    assert digest(folder/'calendar.npz')==info['calendar']
    out=[]
    with np.load(folder/'calendar.npz',allow_pickle=False) as cal:
        saved={}
        for label in ('normal','late'):
            with np.load(folder/(label+'.npz'),allow_pickle=False) as z:
                for k in ('days','tickers','net','paid','before','gross'):
                    np.testing.assert_array_equal(saved.setdefault(k,z[k]),z[k])
                idx=np.searchsorted(cal['days'],z['days'])
                np.testing.assert_array_equal(cal['days'][idx],z['days'])
                schedule=cal[label][idx]
                known=schedule[:,0].astype(bool)
                event=schedule[:,1].astype(bool)
                assert not (event&~known).any()
                np.testing.assert_array_equal(z['available'],known)
                metals7.exact(dict(zip(predictions7.MODELS,z['forecast'].T)),~known)
                friday=schedule[:,3]==4
                annual=np.array([d<'2019' for d in z['days']])
                if label=='normal':
                    original=known,event
                for part,take in [('first',annual),('second',~annual)]:
                    for sub,m in [('событие',event),('пятница',friday&known&~event),
                                  ('прочие',~friday&known&~event),('неизвестно',~known),('все известные',known)]:
                        out.append([label,part,sub,*group(z,take&m)])
                    if not take.any():
                        continue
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
