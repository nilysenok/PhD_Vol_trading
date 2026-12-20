"""Expanding monthly forecasts, purging active notices across the split."""
from collections import defaultdict
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from flow7 import digest
from federal7 import predict
import screen7
import predictions7 as pr


def project(rows,dates,feed):
    index={day:i for i,day in enumerate(dates)}
    output=[]
    for row in rows:
        mask,a,b,_,age,wait,month,dom=feed[index[row.day],:8]
        assert mask==row.x[-1] and row.day.month==month and row.day.day==dom
        week=tuple(float(row.day.weekday()==j) for j in range(1,7))
        x=row.x[:5]+week+(dom,month,int(month%3==0),age*mask,wait*mask,mask)
        output.append(replace(row,x=x,z=(a*mask,b*mask)))
    return output


def expiry(r):
    assert r.x[-1] and r.x[-2]>0
    return r.day.toordinal()+r.x[-2]


def training(rows,first):
    for r in rows:
        assert r.known.astimezone(pr.c.CLOCK).date()<first
    return [r for r in rows if not r.x[-1] or expiry(r)<first.toordinal()]


def keys(rows):
    return [(v.day,v.symbol) for v in rows]


def inputs(d,base,dates,feed):
    flags=np.zeros((len(dates),5))
    flags[:,0]=feed[:,0]
    rows,c,u,p=screen7.panel(d,base,dates,flags)
    return project(rows,dates,feed),c,u,p


def forecast(panels):
    windows=defaultdict(list)
    assert keys(panels[0])==keys(panels[1])
    for i,r in enumerate(panels[0]):
        windows[r.day.replace(day=1)].append(i)
    output=[[],[]]
    logs=[[],[]]
    for first,ix in sorted(windows.items()):
        trains=[training(rows[:ix[0]],first) for rows in panels]
        if any(len(part)<128 or len({r.day for r in part})<63 for part in trains):
            continue
        for rows,train,scored,log in zip(panels,trains,output,logs):
            test=[rows[i] for i in ix]
            support=[r for r in train if r.x[-1]]
            notices={expiry(r) for r in support}
            assert not notices.intersection(expiry(r) for r in test if r.x[-1])
            model,size=predict(train,test,1.,True)
            log.append(dict(month=str(first)[:7],removed=ix[0]-len(train),rows=len(train),
                dates=len({r.day for r in train}),known=len(support),known_dates=len({r.day for r in support}),
                before=len({expiry(r) for r in rows[:ix[0]] if r.x[-1]}),
                notices=len(notices),columns=size,peak=max(float(np.max(np.abs(v))) for v in model.values())))
            for j,r in enumerate(test):
                scored.append((r,{k:pr.c._score(r,float(model[k][j])) for k in pr.MODELS}))
    return list(zip(logs,output))


def measure(folder,d,base,dates,normal,late):
    parts=[inputs(d,base,dates,v) for v in (normal,late)]
    assert parts[0][1:]==parts[1][1:]
    panels=[rows for rows,*_ in parts]
    for rows in panels:
        pr.c._validate(rows)
    estimates=forecast(panels)
    screens={}
    for label,part,est in zip(('normal','late'),parts,estimates):
        rows,c,u,p=part
        log,predicted=est
        target=folder/(label+'.npz')
        with patch.object(pr,'forecasts',return_value=predicted) as invoke:
            results=pr.measure(rows,target,p)
            invoke.assert_called_once_with(rows)
        screens[label]=dict(stats=c,training=log,unresolved=u,results=results,sha=digest(target))
    return screens
