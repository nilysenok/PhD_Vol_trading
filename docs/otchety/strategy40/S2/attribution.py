"""Post-series accounting bridge. No fresh signal search."""
import csv
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from audit import amount,integer
from book import Scenario,charge,price
from k12dev import HERE,TEMP,M,attempt,write,sha,panel


def stats(days,gross,fee,impact,exp,n):
    net=gross-fee-impact
    late=days.year>=2017
    years=((days.max()-days.min()).days+1)/365.25
    late_years=((days.max()-pd.Timestamp('2017-01-01')).days+1)/365.25
    return dict(n=n,active=(net!=0).sum(),years=years,net=net.sum(),gross=gross.sum(),
                fee=fee.sum(),impact=impact.sum(),exposure=exp.mean()*100,
                annual=net.sum()/years/1e5,max_day=exp.max()*100,
                after2016=net[late].sum()/late_years/1e5,late_exp=exp[late].mean()*100,
                annual2=(net.sum()-.4*fee.sum())/years/1e5,
                without3=net.sum()-np.sort(net)[-3:].sum(),without20=net[days.year!=2020].sum(),
                year={str(y):net[days.year==y].sum() for y in days.year.unique()})


def original(p):
    import control_dev as c
    ps=c.ps
    cfg=c.DOC/'varianty/BI03.json'
    v=replace(c.sborka_zagruzka.zagruzit(cfg),dividendy=True)
    names=tuple(ps.variant.BUMAGI)
    per=ps.RAZRABOTKA
    legs=v.S2
    assert len(legs)==2 and all(h.strategiya=='S2' for h in legs)
    assert [h.ves for h in legs]==[1.23,1.4]
    begin=max(ps._nachalo(h.variant.S2,per) for h in legs)
    data={}
    with c.inputs() as (source,rf,digests):
        results=c.s2_only(source,rf,v)
        port=results[0].port
        assert port.index.equals(p.days) and results[1].port.equals(port)
        runs=[c.assembly._bary_chlena(source,h,'S2',(0,),per,names,ps.KOMISSIYA,
                                      False,0,begin,v.dividendy)[0] for h in legs]
    assert ps.KOMISSIYA==.0005
    with (c.DOC/'KRUG_57.csv').open() as f:
        ref=next(r for r in csv.DictReader(f) if r['variant']=='BI03' and r['ispolnenie']=='zakrytie_t')
    assert all(abs(float(ref['S2_'+k])-v)<5e-7 for k,v in results[0].shest.items())
    combined={}
    for label,rows,count in [('BI03',results[0].ryady,len(results[0].sdelki))]+[
            (name,run[0],sum(map(len,run[1].values()))) for name,run in zip(('BF02','AY06'),runs)]:
        def array(field):
            return np.array([pd.Series(rows[t][field],index=pd.DatetimeIndex(rows[t]['dni']))
                             .reindex(p.days,fill_value=0.).to_numpy() for t in names]).T
        g,f,h,e=[array(k) for k in ('gro','kom','net','poz')]
        assert np.allclose(g-f,h,rtol=0,atol=1e-12)
        combined[label]=g,f,h,e
        data[label]=stats(p.days,g.mean(1)*1e7,f.mean(1)*1e7,0*h.mean(1),e.mean(1),count)
    g,f,h,e=combined['BI03']
    assert np.allclose(h.mean(1),port.trading_ret,atol=1e-12,rtol=0)
    assert np.allclose(e.mean(1),port.ekspoziciya,atol=1e-12,rtol=0)
    for k in range(3):
        check=1.23*combined['BF02'][k]+1.4*combined['AY06'][k]
        assert np.allclose(check,combined['BI03'][k],rtol=0,atol=1e-12)
    total=np.zeros_like(e)
    signed=np.zeros_like(e)
    for h,run,label in zip(legs,runs,('BF02','AY06')):
        z=np.array([pd.Series(run[0][t]['znak'],index=pd.DatetimeIndex(run[0][t]['dni']))
                   .reindex(p.days,fill_value=0.) for t in names]).T*h.ves
        total+=combined[label][3]*h.ves-abs(z)
        signed+=z
    assert np.allclose(total+abs(signed),e,rtol=0,atol=1e-12)
    data['inputs']={**digests,**{f.name:sha(f) for f in [
        *[cfg.with_name(z+'.json') for z in ('BF02','AY06','BI03')],
        *[c.bars._put(tf,'razrabotka',None,ix) for ix in (False,True) for tf in ('10m','1d')],
        Path(c.assembly.__file__),Path(ps.__file__)]}}
    data['baseline']=results[0].shest
    return data


def fixed(p,rows):
    actual,whole,continuous=[np.zeros((4,len(p.days))) for _ in range(3)]
    lot_orders=over_in=over_out=0
    peak=0
    for b in rows[rows['q']>0]:
        d,j=int(b['day']),int(b['j'])
        i=d+p.first
        lot=int(b['lot'])
        px=price(b['o'],2)
        quantity=int((Scenario().reserve-2)*20//(2001*px*lot))*lot
        cash=Fraction((Scenario().reserve-2)*20,2001)
        unit=amount(b['o'],1,2)
        assert quantity==cash//(unit*lot)*lot and quantity>=b['q']
        lot_orders+=quantity>b['q']
        over_in+=quantity*100>p.volume[i,j,b['buy']]*10
        over_out+=quantity*100>p.volume[i,j,b['sell']]*10
        for arr,q in [(actual,int(b['q'])),(whole,quantity)]:
            x,f=charge(q,px)
            y,g=charge(q,price(b['x'],-2))
            u,v=amount(b['o'],q,2),amount(b['x'],q,-2)
            assert (x,y,f,g)==(integer(u),integer(v),integer(u/2000),integer(v/2000))
            if arr is actual:
                assert (x,y,f+g,y-x-f-g)==tuple(b[k] for k in ('debit','credit','fee','net'))
            gross=q*(b['x']-b['o'])
            arr[:,d]+=[gross,(f+g)/100,gross-(y-x)/100,x/1e9*b['bars']/p.nbars[i,j]]
        q=float(cash/unit)
        y=q*b['x']*.9998
        gross=q*(b['x']-b['o'])
        continuous[:,d]+=[gross,(float(cash)+y)*.0005,gross-y+float(cash),
                          float(cash)/1e7*b['bars']/p.nbars[i,j]]
    n=(rows['q']>0).sum()
    return dict(actual=stats(p.days,*actual,n),whole=stats(p.days,*whole,n),
                continuous=stats(p.days,*continuous,n),increased=lot_orders,
                violations=[over_in,over_out],observed=[rows['over_in'].sum(),rows['over_out'].sum()])


def main(dest):
    p=panel()
    data=original(p)
    complete={r['id']:r['output'] for r in map(json.loads,(HERE/'journal.jsonl').read_text().splitlines())
              if r['state']=='COMPLETE'}
    cases=list(csv.DictReader((HERE/'CONCENTRATION.csv').open()))
    for name in ('84C','90A','97A'):
        case=next(z for z in cases if z['round']+z['arm']==name)
        run=case['run']
        for f in ('base.npz','summary.json','signals.npz'):
            assert sha(TEMP/run/f)==complete[run][f]
        assert np.array_equal(np.load(TEMP/run/'signals.npz')['days'],p.days.values)
        with np.load(TEMP/run/'base.npz') as books:
            z=fixed(p,books[name[-1]])
        a=json.loads((TEMP/run/'summary.json').read_text())['scenarios']['base']['arms'][name[-1]]
        actual=z['actual']
        assert abs(actual['net']-a['net'])<1e-6 and abs(actual['exposure']-a['exposure_pct'])<1e-7
        z['factor']=data['BI03']['exposure']/actual['exposure']
        z['scaled_return']=actual['annual']*z['factor']
        z['scaled_dd']=a['drawdown_pct']*z['factor']
        z['needed']=4.4/actual['annual']
        z['source']=run
        data[name]=z
    write(dest/'attribution.json',data)
    print(data['baseline'])


if __name__=='__main__':
    with attempt(sys.argv[1],['attribution.py','control_dev.py','ATTRIBUTION.md','audit.py',
                               'book.py','CONCENTRATION.csv','RESULTS.csv','ANALYSIS.md']) as dest:
        main(dest)
