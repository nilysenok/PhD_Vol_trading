"""Only previous-year liquidations of D may influence a decision."""
import numpy as np
from .rules276 import OTHERS,FILES as OLD
from .rules282 import common,VARIABLE,PAIRS,GROUPS
from .rules267 import detail as history,MATCH

FILES=(*OLD,'rules276.py','rules282.py')
GROUP=np.array([min([j,*OTHERS[j]]) if j in OTHERS else -1 for j in range(17)])


def choice(p,key,i,j,cfg,prior):
    year=p.year[i]
    if year==2015 or key=='D':
        return 1,0,0
    day=prior['day']+prior['sell']//54+p.first
    rows=prior[p.year[day]==year-1]
    if key=='B':
        near=abs(rows['buy']-cfg.delay-p.entries[key][i,j])==3
        data=rows[near]
        bad=(data['over_in']|data['over_out']).sum()
        return int(len(data)<10 or 3*bad<len(data)),0,len(data)
    other=GROUP[rows['j']]!=GROUP[j]
    data=rows[other if key=='A' else ~other]
    if key=='A':
        px=p.open[data['day']+p.first,data['j'],data['buy']-cfg.delay-3]
        count=(data['x']>=px).sum()
        return 1,int(len(data)>=20 and 2*count<len(data)),len(data)
    if len(data)<10:
        return 1,0,len(data)
    month=p.month[data['day']+data['sell']//54+p.first]
    totals=[data['net'][month==m].sum() for m in np.unique(month)]
    return int(sum(totals)>max(totals)),0,len(data)


def prepare(p,key,row,cfg,prior):
    i,j=row['day']+p.first,row['j']
    row['effective'],row['short'],row['training']=choice(p,key,i,j,cfg,prior)
    p.short=bool(row['short'])


def rules(p):
    p.year=p.calendar.year.to_numpy()
    p.month=p.calendar.month.to_numpy()
    p.training=True
    p.extra_fields=[('effective','i1'),('short','i1'),('training','i4')]
    p.prepare=prepare
    p.adjust=True
    p.execute=lambda p,k,i,j,o,q,cost,cfg,limit:62 if p.short else limit
    return common(p)


def detail(p,b,arr,cfg):
    extra=history(p,b,arr,cfg)
    ref=b['D']
    y=p.year[ref['day']+p.first]
    for k,x in b.items():
        used=x['q']>0
        assert np.array_equal(x['q'][used],ref['q'][used])
        changed=ref['sell']!=x['sell']
        if k!='A':
            assert np.array_equal(ref['net'][used],x['net'][used])
        d=x['net']-ref['net']
        by_year=[d[y==year].sum()/100 for year in range(2015,2022)]
        extra[k].update(changed_year=[(changed&(y==year)).sum() for year in range(2015,2022)],
                        delta_year=by_year,after=sum(by_year[2:])-max(by_year[2:]),
                        changes=[(changed&m).sum() for m in (x['day']<p.split,x['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['equal' if k=='A' else 'comparison'])>0,years=t['after']>0)


def power(k,s):
    t=s['extra'][k]
    return min(t['changes'])>=10 and min(t['paired'])>=20
