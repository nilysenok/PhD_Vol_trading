"""Reconcile 378–417 ledgers, costs, cuts, realised daily overlap with BI03 and 338A."""
import csv
import json
import sys
import numpy as np
import pandas as pd
from series04.economics import reconcile, payment as regular
from series08.economics import tails
from k12dev import TEMP,attempt,panel,sha,write
from series02.reference import read
from .runner import FOLDER
from book import charge,price
from audit import integer,amount


def payment(row,qty,buy):
    if not buy and 'passive' in row.dtype.names and row['passive']:
        received,fee=charge(qty,price(row['x'],0))
        v=amount(row['x'],qty,0)
        assert (received,fee)==(integer(v),integer(v/2000))
        return received-fee
    return regular(row,qty,buy)


def joint(x,y):
    mask=(x<0)&(y<0)
    return dict(count=mask.sum(),own=x[mask].sum()/100,other=y[mask].sum()/100,
                common_loss=-np.maximum(x[mask],y[mask]).sum()/100,
                total_loss=-x[x<0].sum()/100,opposite=((x<0)&(y>0)).sum())


def old(p):
    prior=FOLDER.parent/'series08'
    record,=[x for x in map(json.loads,(prior/'journal.jsonl').read_text().splitlines())
             if x['state']=='COMPLETE' and x['id']=='r338a']
    f=TEMP/'r338a'/'base.npz'
    assert sha(f)==record['output'][f.name]
    with np.load(f) as a:
        book=a['A']
    money=reconcile(book,p)['net']
    row,=[r for r in csv.DictReader((prior/'SERIES.csv').open()) if r['key']=='338A']
    assert money.sum()==round(100*float(row['net']))
    return book[book['q']>0],money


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


def analyse(out):
    records={r['id']:r['output'] for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
             if r['state']=='COMPLETE'}
    p=panel()

    live,ref=read(p.days)
    earlier,anchor=old(p)
    losses={}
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
        reference,=[d for u,d,o in r['pairs'] if k==u and not o]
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
        extra=s['base']['extra'][k]
        x=b[b['q']>0]
        z=losses[key]=dict(bi=joint(v,ref*100),previous=joint(v,anchor.sum(1)),
                           previous_stock=joint(m['net'],anchor))
        if key.startswith('414'):
            assert all(np.array_equal(earlier[f],x[f]) for f in ('day','j','buy','o'))
            for field in ('q','sell','net'):
                z[field+'_same']=(earlier[field]==x[field]).sum()
            z['earlier_minus_observed']=opening(earlier,x)
            z['difference']=dict()
            for name,part in zip(('first','last'),np.split(m['net']-anchor,[p.split])):
                z['difference'][name]=part.sum()/100
        line.update(first_cash=(x['net']-x['next_net']).sum()/100,overnight=extra['gap'],
                    nights=extra['nights'],claims=extra['claims'],idle=a['idle_days'],
                    index_early=round(extra['market'][0],2),index_late=round(extra['market'][1],2),
                    debit=x['debit'].sum()/100,
                    pressure_debit=x['debit'][x['over_in']|x['over_out']].sum()/100,
                    over_in_net=x['net'][x['over_in']].sum()/100,
                    over_out_net=x['net'][x['over_out']].sum()/100,
                    delta_bi=round(a['net']-ref.sum(),2),
                    adjusted=t['adjusted'],bound=t['blocks']['21']['lb'])
        line.update(interest=round(s['base']['extra'][k]['interest'],2),
                    day_only=(x['sell']<54).sum(),
                    total_pct=round(a['annual_pct']+a['free_annual_pct'],7),
                    fills=a['coverage']['n'],days=active.sum(),pressure=pressure.sum(),
                    pressure_net=b['net'][pressure].sum()/100,normal_net=b['net'][~pressure].sum()/100,
                    common=c.sum(),same=v[c].sum()/100,bi_same=round(ref[c].sum(),2),
                    own=u.sum(),outside=v[u].sum()/100,bi_only=round(ref[~active].sum(),2),
                    since2017=round(v[later].sum()/1e7/years,7),best3=' '.join(
                        str(p.days[j].date()) for j in np.argsort(-v,kind='stable')[:3]))
        for sc in ('base','b7','b12','late','joint'):
            with np.load(saved(sc+'.npz')) as src:
                book=src[k]
                control=src[reference]
            daily=reconcile(book,p)['net']
            tails(daily,sc,line,p.split)
            compare=reconcile(control,p)['net']
            assert compare.sum()==round(s[sc]['arms'][reference]['net']*100)
            delta={}
            tails(daily-compare,sc,delta,p.split)
            for key_type,table,tag in [('cut',line,'cut'),('delta_cut',delta,'delta_cut')]:
                observed=[table[sc+'_cut_'+u] for u in ('early','late')]
                assert observed==s[sc]['extra'][k][key_type]
                for h,z in zip(('early','late'),observed):
                    line[sc+'_'+tag+'_'+h]=z
            cash=daily.sum(1)
            line[sc+'_no20']=cash[p.days.year!=2020].sum()/100
            assert cash.sum()==round(s[sc]['arms'][k]['net']*100)
            line[sc]=cash.sum()/100
            for prefix,ledger in [('own',daily),('contrast',daily-compare)]:
                total=ledger.sum(1)
                no3=total.copy()
                no3[np.argsort(-total,kind='stable')[:3]]=0
                for label,vec in [('full',total),('no3',no3)]:
                    for side,part in zip(('first','last'),np.split(vec,[p.split])):
                        line[sc+'_'+prefix+'_'+label+'_'+side]=part.sum()/100
            line[sc+'_halves']=int(min(cash[:p.split].sum(),cash[p.split:].sum())>0)
            line[sc+'_no3']=(cash.sum()-np.sort(cash)[-3:].sum())/100
            if sc=='late':
                z=cost[key]=opening(b,book)
                line.update(lost_fills=z['base']-z['common'],added_fills=z['delayed']-z['common'])
                assert round(z['loss']*100)==round(100*(a['net']-line[sc]))
                assert sum(round(z[field]*100) for field in ('entry','sale','unmatched','volume'))==round(z['loss']*100)
        assert line['base_no3']==float(row['no3'])
        line.update(no20=row['no20'],history=row['history'])
        lines.append(line)
    assert len(lines)==len(set(x['key'] for x in lines))==120
    with (out/'SERIES.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=lines[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(lines)
    write(out/'OPENING.json',cost)
    write(out/'LOSSES.json',losses)
    print(len(lines),len(cost))


if __name__=='__main__':
    files=['../series04/economics.py','../series08/economics.py','../series08/SERIES.csv','../series08/VERIFY338.md','economics.py','RESULTS.csv','CONCENTRATION.csv','summary.py','../series02/reference.py','runner.py',
           '../ATTRIBUTION.json','../COMMON.json','../SERIES.csv','../book.py','../audit.py']
    with attempt(sys.argv[1],files,FOLDER) as output:
        analyse(output)
