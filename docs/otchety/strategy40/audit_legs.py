"""Prespecified decomposition of S2 BI03 in development. Never call BF02 or the pair."""
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from audit_feasible377 import MASK, NAMES, PIN, OUTPUT
from audit_reversal import DATA, HERE, signed, require

REPO=HERE.parents[3]/'PhD_Vol_trading_gl3v_kontr'
GIT='4b6c8e2d6ff4c60c19fcf2c2f55af5d6311069ce'
MODULE=REPO/'moex_volatility/kontr/pravila'
FILES={
    MASK:PIN,
    MASK.with_name('indeks_10m.parquet'):'8a98bf3fb1758a074dc7cea399c610b250ba56c4f9b828ddf5990ca97fb73661',
    DATA.parent/'references/s2_events.csv':'1863d0e5bc1e81d14966d34eb6c432f8e593dcbf9f140a182e67850d85146b49',
    DATA/'calendar02a/reference.npz':'a4487c7e2b3bf323772ad04223bd67bdfecdbf1944e4c43bd923246eeca2b043',
    HERE/'S2/ATTRIBUTION.json':'28fe375a323f3774648d27340e712f232ed98235774f4ce60665df5ff41046be',
    REPO/'docs/plany/kontr/pravila/varianty/AY06.json':'ea6059c2ce1f987ff802507474162f6fb8db1438080fe0aec91d180824be9d64',
    OUTPUT/'ay_independent.py':'a916897dc409de57083811f98ffe74868d85fd3ed82f1da058799ed692f14c96',
    OUTPUT/'index_01.jsonl':'7c5b18808c1cfbe5b83da6dfaad51c965ee7f1e55b0eb022e4bd99689ea31d86',
}
EPS=1e-8  # RUB. Aggregate check allows 1e-6 RUB.
FIRST='2015-03-27'
LAST='2021-12-30'


def stock(frame):
    return tuple(frame[k].to_numpy() for k in ('datetime','high','low','close'))


def market(data,index=False):
    import pyarrow.parquet as pq
    pqdata=pq.read_table(BytesIO(data),columns=['datetime','open','high','low','close','volume','sessiya','ticker'],
                         filters=[('datetime','>=',datetime(2014,6,2)),('datetime','<',datetime(2021,12,31))])
    f=pqdata.to_pandas()
    t=f.datetime
    require(len(f)==(102873 if index else 1896587) and t.dt.tz is None and t.eq(t.dt.floor('10min')).all(),
            'bar calendar')
    require(t.min()>=datetime(2014,6,2) and str(t.max().date())==LAST and
            not f.duplicated(['datetime','ticker']).any(),'market bounds')
    mins=t.dt.hour*60+t.dt.minute
    require((mins.between(590,1139)==f.sessiya.eq('osnovnaya')).all(),'session')
    group={k:g.drop(columns='ticker').sort_values('datetime').reset_index(drop=True)
           for k,g in f.groupby('ticker',observed=True)}
    if index:
        require(len(group)==1,'index names')
        return next(iter(group.values()))
    require(set(group)==set(NAMES),'stock names')
    return group


def payments(raw):
    out={k:[] for k in NAMES}
    for r in csv.DictReader(StringIO(raw.decode('utf-8-sig'))):
        date=r['last_cum_date']
        require(max(date,r['record_date'])<=LAST,'event cutoff')
        if r['godna_korr']=='1' and '2014-06-02'<=date<LAST and r['ticker'] in out:
            out[r['ticker']].append((date,float(r['dps_v_cenah'])))
    return out


def base(b):
    with np.load(BytesIO(b),allow_pickle=False) as raw:
        days=raw['days'].astype('datetime64[D]')
        net=raw['net']
        exp=raw['exp']
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            (str(days[0]),str(days[-1]))==(FIRST,LAST),'calendar')
    require(net.shape==exp.shape==days.shape and np.isfinite(net+exp).all(),'reference shape')
    return days,net,exp


def original(panel,index,raw,days,prior):
    from moex_volatility.kontr.pravila import dividendy, krug, pokazateli_schet as ps
    from moex_volatility.kontr.pravila import sborka_schet as assembly, sborka_zagruzka
    for m in (ps,assembly):
        p=Path(m.__file__)
        require(p.parent==MODULE,'module')
        signed(p,prior['inputs'][p.name])
    def only(tf,x):
        require(tf=='10m','only M10')
        return x
    per=ps.RAZRABOTKA
    require((str(per.nachalo.date()),str(per.konec.date()))==(FIRST,LAST) and
            set(ps.variant.BUMAGI)==set(panel) and ps.KOMISSIYA==.0005,'frozen setup')
    v=ps.variant.iz_slovarya(json.loads(raw['AY06.json']))
    require(v.id=='AY06' and v.den=='osnovnaya' and v.S2.napravleniya=='dlinnye','only AY06')
    events=dividendy.zagruzit(per.konec,BytesIO(raw['s2_events.csv']))
    source=krug.istochnik(lambda tf:only(tf,panel),lambda tf:only(tf,index),sobytiya_tablica=events)
    c=sborka_zagruzka.Chlen(v,'S2',1.4,'zakrytie_t')
    rows,trades,entries=assembly._bary_chlena(source,c,'S2',(0,),per,tuple(ps.variant.BUMAGI),.0005,
                                             False,0,per.nachalo,True)[0]
    require(sum(len(x) for x in trades.values())==prior['AY06']['n']==43,'trades')
    for k in NAMES:
        nb=ps.signaly.gotovit(source,k,'S2',v.S2,True,v.den)
        d=nb.t.astype('datetime64[ns]').astype('datetime64[D]')
        take=(d>=days[0])&(d<=days[-1])
        require(np.array_equal(rows[k]['dni'],d[take]),'dates')
        rows[k].update(close=nb.c[take],signal=nb.sig[take],cross=nb.vyh[take],entry=entries[k])
    return rows


def compare(panel,index,events,originals,days):
    from science.S2.ay_independent import ay06
    delta=0.
    m={k:np.zeros((len(days),17)) for k in ('net','gro','kom','poz','buy','sell')}
    times={k:Counter() for k in ('signal','buy','sell','cross_exit')}
    by_name={}
    for j,k in enumerate(NAMES):
        a=ay06(k,stock(panel[k]),stock(index),events[k])
        b=originals[k]
        require(np.array_equal(a['days'],b['dni']) and np.array_equal(a['days'][a['buy']],b['entry']),k+' entries')
        i=np.searchsorted(days,a['days'])
        require(np.array_equal(days[i],a['days']),k+' dates')
        for field in ('signal','cross','poz','kom'):
            require(np.array_equal(a[field],b[field]),k+' '+field)
        require(np.allclose(a['close'],b['close'],rtol=1.e-12,atol=0),k+' close')
        for field in ('net','gro'):
            err=float(np.abs(a[field]-b[field]).max())
            require(err<=1.e-12,k+' '+field)
            delta=max(delta,err)
        for field in m:
            m[field][i,j]=a[field]
        for field,counts in times.items():
            mask=(a['sell']&a['cross']) if field=='cross_exit' else a[field]
            lag=a['index_last'][mask]-a['last'][mask]
            counts.update(str(int(x)) for x in lag)
        by_name[k]=dict(net=float(a['net'].sum()*1e7/17),n=int(a['buy'].sum()),
                        late=int(np.sum(a['buy']&(a['index_last']>a['last']))))
    require(m['poz'].sum()==214 and m['sell'].sum()==m['buy'].sum()==43,'positions')
    return m,dict(max_error=delta,minutes=times,names=by_name)


def check_sums(net,years,old):
    v={'net':net.sum(),'without20':net[years!=2020].sum(),'without3':net.sum()-np.sort(net)[-3:].sum()}
    delta=max(abs(x-old[k]) for k,x in v.items())
    for y in range(2015,2022):
        delta=max(delta,abs(net[years==y].sum()-old['year'][str(y)]))
    require(delta<1e-6 and np.sum(abs(net)>EPS)==old['active'],'published totals')
    return float(delta)


def joint(ay,bf,total):
    require(len(ay)>1 and np.allclose(ay+bf,total,rtol=0,atol=EPS),'identity')
    joint=(abs(ay)>EPS)&(abs(bf)>EPS)
    both=(ay<-EPS)&(bf<-EPS)
    offset=joint&(np.sign(ay)!=np.sign(bf))
    v=np.cov(ay,bf,ddof=1)
    require(np.isclose(v.sum(),np.var(total,ddof=1),rtol=1e-12,atol=1e-8),'variance')
    def part(mask):
        return [int(mask.sum()),float(ay[mask].sum()),float(bf[mask].sum()),float(total[mask].sum())]
    return dict(all=part(np.ones(len(ay),bool)),shared=part(joint),loss=part(both),offset=part(offset),
                ay_only=part((abs(ay)>EPS)&~joint),bf_only=part((abs(bf)>EPS)&~joint),
                worst=float(total.min()),covariance=v.tolist(),corr=float(np.corrcoef(ay,bf)[0,1]),
                common_variance=float(2*v[0,1]/v.sum()))


def audit(emit):
    def git(*args):
        return subprocess.check_output(['git','-C',str(REPO),*args],text=True).strip()
    require(git('rev-parse','HEAD')==GIT and not git('status','--porcelain','--','moex_volatility/kontr/pravila'),
            'fixed code')
    raw={p.name:signed(p,pin) for p,pin in FILES.items()}
    # From here on all market inputs are in memory. Do not follow a default CSV path.
    def guard(event,args):
        if event=='open' and isinstance(args[0],(bytes,str)):
            p=Path(os.fsdecode(args[0])).absolute()
            if (REPO in p.parents or DATA.parents[2] in p.parents) and p.suffix.lower() in (
                    '.csv','.parquet','.json','.npz','.feather','.npy','.jsonl'):
                raise PermissionError('unbound input '+p.name)
    sys.addaudithook(guard)
    old=json.loads(raw['ATTRIBUTION.json'])
    for k in ('AY06.json','bars_10m.parquet','indeks_10m.parquet'):
        require(old['inputs'][k]==sha256(raw[k]).hexdigest(),'prior input')
    days,total,exp=base(raw['reference.npz'])
    years=days.astype('datetime64[Y]').astype(int)+1970
    check_sums(total,years,old['BI03'])
    require(np.sum((total!=0)|(exp>0))==261,'reference activity')
    emit('PINS',days=len(days),files=len(raw))
    bars=market(raw['bars_10m.parquet'])
    index=market(raw['indeks_10m.parquet'],True)
    from audit_ay_index import diagnose
    expected=json.loads(raw['index_01.jsonl'].splitlines()[-1])
    anomalies=diagnose(index)
    require(anomalies=={k:expected[k] for k in ('last','bars')},'index envelope drift')
    emit('INDEX',**anomalies)
    events=payments(raw['s2_events.csv'])
    sys.path.insert(0,str(REPO))
    rows=original(bars,index,raw,days,old)
    emit('ORIGINAL',names=len(rows))
    m,meta=compare(bars,index,events,rows,days)
    ay=m['net'].mean(1)*1e7
    bf=(total-1.4*ay)/1.23
    for x,k in [(m['kom'].mean(1).sum()*1e7,'fee'),(m['gro'].mean(1).sum()*1e7,'gross'),
                (100*m['poz'].mean(),'exposure')]:
        require(abs(x-old['AY06'][k])<1e-6,k)
    eps=[check_sums(n,years,old[k]) for n,k in [(ay,'AY06'),(bf,'BF02')]]
    require(not np.any((np.abs(bf)>0)&(np.abs(bf)<=EPS)&(np.abs(bf)>1e-9)),'ambiguous remainder')
    emit('COMPARE',balances=eps,**meta)
    for name,mask in [('all',years>0),('first',years<=2018),('second',years>=2019)]:
        emit('PART',name=name,**joint(1.4*ay[mask],1.23*bf[mask],total[mask]))
    from science.S2.gap_clock import timing
    emit('CLOCK',**timing(bars,days,abs(bf)>EPS))


def run(target):
    require(re.fullmatch(r'legs_[0-9]{2}\.jsonl',target),'name')
    codes=[Path(__file__),OUTPUT/'ay_independent.py',OUTPUT/'gap_clock.py',HERE/'audit_feasible377.py',
           HERE/'audit_reversal.py',HERE/'audit_ay_index.py']
    with (OUTPUT/target).open('x') as out:
        def emit(event,**fields):
            row=dict(event=event,utc=datetime.now(timezone.utc).isoformat(),candidates=0,**fields)
            print(json.dumps(row,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code={p.name:sha256(p.read_bytes()).hexdigest() for p in codes},
             repo=GIT,pins={p.name:v for p,v in FILES.items()})
        try:
            audit(emit)
        except BaseException as e:
            emit('STOP',message=str(e)[:120],kind=type(e).__name__)
            raise
        emit('PASS')


if __name__=='__main__':
    run(sys.argv[1])
