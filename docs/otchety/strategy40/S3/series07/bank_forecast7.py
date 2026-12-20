"""Paired predictions, four clocks and one predetermined incremental question per attempt."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from flow7 import digest
import federal7
import predictions7 as pr
import screen7


def project(n,rows,dates,feed):
    assert n in (327,328)
    index={day:i for i,day in enumerate(dates)}
    output=[]
    for r in rows:
        day=r.day
        v=feed[index[day]]
        assert v[0]==r.x[-1] and (v[0] or not v[11:16].any())
        week=tuple(float(day.weekday()==j) for j in range(1,7))
        x=r.x[:5]+week+(day.day,day.month,v[16],v[14],v[13])
        z=tuple(v[11:13])
        if n==328:
            x=x+(z[0],)
            z=z[1:]
        output.append(replace(r,x=x+(v[0],),z=z))
    return output


def training(log):
    def predict(train,test,penalty,quadratic):
        n=len({r.day for r in train})
        assert n>=63 and len(train)>=128
        known=[r for r in train if r.x[-1]]
        models,size=federal7.predict(train,test,penalty,quadratic)
        log.append(dict(month=str(test[0].day)[:7],rows=len(train),dates=n,known=len(known),
             known_dates=len({r.day for r in known}),columns=size,
             peak=max(float(np.max(np.abs(v))) for v in models.values())))
        return models,size
    return predict


def measure(n,folder,d,base,dates,feeds):
    screens={}
    for label,feed in feeds.items():
        flags=np.zeros((len(dates),5))
        flags[:,0]=feed[:,0]
        rows,coverage,unresolved,prior=screen7.panel(d,base,dates,flags)
        scored=project(n,rows,dates,feed)
        target=folder/(label+'.npz')
        log=[]
        with patch.object(pr.c,'_predict',training(log)):
            results=pr.measure(scored,target,prior)
        screens[label]=dict(stats=coverage,training=log,unresolved=unresolved,results=results,sha=digest(target))
    return screens
