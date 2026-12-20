"""Accounting only. Reconcile archived executions with the same BI03 calendar."""
import csv
import json
import sys
import numpy as np
import pandas as pd
from audit import integer,amount
from book import charge,price,matrices,Scenario
from k12dev import TEMP,attempt,panel,sha,write
from series02.reference import read
from .runner import FOLDER
from k12dev import NAMES


def payment(row,qty,buy):
    assert row['side']==1
    px=row['o'] if buy else row['x']
    bp=2 if buy else -2
    paid,fee=charge(qty,price(px,bp))
    cash=amount(px,qty,bp)
    assert (paid,fee)==(integer(cash),integer(cash/2000))
    return paid+fee if buy else paid-fee


def opening(b,l):
    def keyed(rows):
        v={}
        for r in rows[rows['q']>0]:
            key=(r['day'],r['j'])
            assert key not in v
            q=int(r['q'])
            assert payment(r,q,False)-payment(r,q,True)==r['net']
            v[key]=r
        return v
    left,right=keyed(b),keyed(l)
    both=set(left)&set(right)
    delta=exit_delta=0
    for key in both:
        a,c=left[key],right[key]
        q=int(min(a['q'],c['q']))
        delta+=payment(c,q,True)-payment(a,q,True)
        exit_delta+=payment(a,q,False)-payment(c,q,False)
    total=b['net'].sum()-l['net'].sum()
    missed=sum(left[k]['net'] for k in set(left)-both)-sum(right[k]['net'] for k in set(right)-both)
    return dict(common=len(both),base=len(left),delayed=len(right),
                loss=total/100,entry=delta/100,sale=exit_delta/100,
                unmatched=missed/100,volume=(total-delta-exit_delta-missed)/100)


def reconcile(book,p):
    m=matrices(p,book,Scenario())
    nets=np.zeros_like(m['net'])
    active=np.zeros_like(nets,bool)
    for r in book[book['q']>0]:
        d,j=r['day'],r['j']
        active[d,j]=True
        nets[d,j]+=r['net']-r['next_net']
        if r['sell']>=54:
            nets[d+1,j]+=r['next_net']
            active[d+1,j]=True
        else:
            assert not r['next_net']
    assert np.array_equal(nets,m['net']) and np.array_equal(active,m['active'])
    return m


def tails(net,sc,line):
    main=net.sum(0).argmax()
    days=np.argsort(net.sum(1),kind='stable')[-3:]
    keep=np.ones(len(net),bool)
    keep[days]=False
    sub=net[keep]
    left=sub.sum()-sub[:,main].sum()
    line.update({sc+'_leader':NAMES[main],sc+'_leader_net':net[:,main].sum()/100,
                 sc+'_no_stock':(net.sum()-net[:,main].sum())/100,
                 sc+'_no3_stock':left/100,sc+'_no3_worst':(sub.sum()-sub.sum(0).max())/100})


def analyse(out):
    records={r['id']:r['output'] for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
             if r['state']=='COMPLETE'}
    p=panel()
    p.reuse=True
    live,ref=read(p.days)
    later=p.days.year>=2017
    years=((p.days[-1]-pd.Timestamp('2017-01-01')).days+1)/365.25
    lines=[]
    cost={}
    for row in csv.DictReader((FOLDER/'CONCENTRATION.csv').open()):
        run=row['run']
        def saved(file):
            path=TEMP/run/file
            assert sha(path)==records[run][file]
            return path
        key=row['key']
        k=key[-1]
        r=json.loads(saved('summary.json').read_text())
        s=r['scenarios']
        a=s['base']['arms'][k]
        t=s['base']['tests'][k]
        with np.load(saved('base.npz')) as src:
            b=src[k]
        m=reconcile(b,p)
        v=m['net'].sum(1)
        active=m['active'].any(1)
        c=active&live
        u=active&~live
        assert v.sum()==round(a['net']*100)==round(float(row['net'])*100)
        assert v[c].sum()==round(r['attribution'][k]['net']*100)
        assert abs(ref[c].sum()-r['attribution'][k]['bi'])<1e-6
        assert v[u].sum()==round(r['attribution'][k]['outside']*100)
        assert c.sum()==r['attribution'][k]['dates'] and u.sum()==r['attribution'][k]['additional']
        assert abs(a['net']-a['gross']+a['fee']+a['impact'])<1e-6
        pressure=b['over_in']|b['over_out']
        line=dict(key=key,powered=row['powered'],goals=sum(t['goals']))
        for f in ('sharpe','annual_pct','drawdown_pct','positive_pct','exposure_pct','free_annual_pct',
                  'turnover','gross','fee','impact','net','over_buy','over_sell'):
            line[f]=round(a[f],7)
        line.update(interest=round(s['base']['extra'][k]['interest'],2),
                    night=s['base']['extra'][k]['count'],
                    total_pct=round(a['annual_pct']+a['free_annual_pct'],7),
                    fills=a['coverage']['n'],days=active.sum(),pressure=pressure.sum(),
                    pressure_net=b['net'][pressure].sum()/100,normal_net=b['net'][~pressure].sum()/100,
                    common=c.sum(),same=v[c].sum()/100,bi_same=round(ref[c].sum(),2),
                    own=u.sum(),outside=v[u].sum()/100,bi_only=round(ref[~active].sum(),2),
                    since2017=round(v[later].sum()/1e7/years,7),best3=' '.join(
                        str(p.days[j].date()) for j in np.argsort(v)[-3:][::-1]))
        for sc in ('base','b7','b12','late','joint'):
            with np.load(saved(sc+'.npz')) as src:
                book=src[k]
            daily=reconcile(book,p)['net']
            tails(daily,sc,line)
            cash=daily.sum(1)
            line[sc+'_no20']=cash[p.days.year!=2020].sum()/100
            assert cash.sum()==round(s[sc]['arms'][k]['net']*100)
            line[sc]=cash.sum()/100
            line[sc+'_halves']=int(min(cash[:p.split].sum(),cash[p.split:].sum())>0)
            line[sc+'_no3']=(cash.sum()-np.sort(cash)[-3:].sum())/100
            if sc=='late' and key in '152C 153A 165B 166B 171A 173B 175A 177A 177B 177C'.split():
                cost[key]=opening(b,book)
        assert line['base_no3']==float(row['no3'])
        line.update(no20=row['no20'],history=row['history'])
        lines.append(line)
    assert len(lines)==len(set(x['key'] for x in lines))==120
    with (out/'SERIES.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=lines[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(lines)
    write(out/'OPENING.json',cost)
    print(len(lines),len(cost))


if __name__=='__main__':
    files=['economics.py','RESULTS.csv','CONCENTRATION.csv','summary.py','../series02/reference.py','runner.py',
           '../ATTRIBUTION.json','../COMMON.json','../SERIES.csv','../book.py','../audit.py']
    with attempt(sys.argv[1],files,FOLDER) as output:
        analyse(output)
