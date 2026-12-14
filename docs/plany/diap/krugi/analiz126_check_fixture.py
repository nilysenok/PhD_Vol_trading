"""Generated archives for the C126 diagnostic CLI only. No strategy calls."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import log
import pandas as pd
from analiz124_check import drawdowns
from analiz124_effects_check import require
from analiz126_check_effects import actions, sync_components, criteria
from analiz125_check_effects import traces

R,P,U,RAW,D,END = pd.to_datetime(['2018-12-27','2018-12-28','2018-12-31','2019-01-01','2019-01-02','2019-01-03'])
WARM = pd.Timestamp('2014-12-29')
STD = [WARM,R,P,U,D,END]
LEADS = ('CTRL','REF118','AGE','SELL','LAG','PRICEUP','PRICEDOWN','OLDUP','OLDDOWN','OLDLAG')
EXTRA = {'AGE':[0,3,4,5], 'SELL':[1,6], 'LAG':[2,7], 'PRICEUP':[5], 'PRICEDOWN':[6],
         'OLDUP':[0,5], 'OLDDOWN':[1,6], 'OLDLAG':[2,7], '1':[0,3,4], '2':[1], '3':[2]}


def bars(fills):
    pos,days,trades = [],[],[]
    for i in range(17):
        t = 'T'+str(i)
        active = False
        for d in sorted(STD+([RAW] if i==4 else [])):
            buy,sell = (t,d) in fills,active
            hour = 20 if d==RAW else 11
            base = 100 if d != END else 102
            before = d+pd.Timedelta(hours=hour)
            after = d+pd.Timedelta(minutes=1100 if d!=RAW else 1210)
            pos.extend([(t,before,0.,base,base,0.),(t,after,float(buy),base,base,0.)])
            delta = int(sell)+int(buy)
            fee = .0005*delta
            net = (log(1.02) if sell and d==END else 0.)-fee
            days.append((t,d,net,delta,fee,int(buy),1. if sell else .5 if buy else 0.))
            require(not (buy and sell),'duplicate trade day')
            if sell:
                trades.append((t,entered,before,len(trades),net-.0005))
            active = buy
            if buy:
                entered = after
    tr = pd.DataFrame(trades,columns='ticker vhod vyhod trade_id rezultat'.split())
    top = tr.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True]).head(1)
    daily = pd.DataFrame(days,columns='ticker den net oborot komissiya vhody eksp'.split())
    depth = sum(z['dd'] for z in drawdowns(daily[daily.den>=R])['drawdowns'].values())*100/17
    return dict(positions=pd.DataFrame(pos,columns='ticker vremya position open close div'.split()),
                dni=daily,rate=pd.DataFrame(dict(date=sorted(STD+[RAW]),rate=[.1]*7)),
                trades=tr,best5_selected=top),depth


def sample(key,cash):
    label = key.split('-')[0] if not key.startswith(('S5-','S6-')) else key[-1]
    ref = label=='REF118'
    extras = [] if cash else EXTRA.get(label,[])
    events,evenings,decisions,orders,ledger = [],[],[],[],[]
    fills = {}
    for i in range(17):
        t = 'T'+str(i)
        for day in STD:
            at = day+pd.Timedelta(minutes=1070)
            base = not cash and ((day in [R,P] and i in (0,3,4,5)) or (day==U and i in (3,4)))
            extra = day==D and i in extras
            neg = not cash and day in [R,P] and i in (1,6)
            stats = dict(A='1' if base else '-1' if neg else '0',
                         n=1 if base or neg else 2 if day in [P,D] and i==2 else 0)
            reason = 'base' if base else 'extra' if extra else 'sell' if neg else 'history'
            if extra:
                start = R if label.startswith('OLD') else P
                kind = '1' if i in (0,3,4,5) else '-1' if i in (1,6) else '0'
                stats.update(s=str(start.date()),u=str(U.date()),a=kind,
                             count=1 if kind!='0' else 2 if i==2 and start==P else 0)
                if i in (2,7):
                    stats['group'] = ['T0','T3'] if start==P else ['T0','T3','T4']
            if ref:
                reason = 'accepted' if base else 'none'
            evenings.append((t,day,reason,base or extra,json.dumps(stats)))
            if not (base or extra):
                continue
            src = t+'-'+str(day.date())
            events.append((src,t,day,at))
            ok = not (extra and i==3)
            decisions.append((src,at,ok,'selected' if ok else 'occupied_or_closed_day',t))
            if ok:
                status = 'div' if day in (R,P) else 'filled'
                orders.append((src,status))
                if status=='filled':
                    fills[t,day]=src
    tables,depth = bars(fills)
    for tr in tables['trades'].itertuples():
        src = fills[tr.ticker,tr.vhod.normalize()]
        ledger.extend([(src,tr.ticker,tr.vhod,'entry'),(src,tr.ticker,tr.vyhod,'cap')])
    tables.update(events=pd.DataFrame(events,columns='source_id ticker signal_date signal_time'.split()),
                  evening=pd.DataFrame(evenings,columns='ticker day reason admitted stats'.split()),
                  decisions=pd.DataFrame(decisions,columns='source_id decision_time selected reason ticker'.split()),
                  orders=pd.DataFrame(orders,columns='source_id status'.split()),
                  ledger=pd.DataFrame(ledger,columns='source_id ticker timestamp reason'.split()))
    gates = dict(sharpe=False,measure=True,years=False,drawdown=True,without_best5=False)
    m = dict(years={str(y):0. for y in range(2015,2022)}, prosadka_pct=depth, mera=1.,
             sharpe_ew=0.,without_best5=0.,primary_screen=gates)
    return tables,m


def archive(root,cash):
    root.mkdir()
    ids = [f'{p}-S{s}' for p in LEADS for s in (5,6)]
    ids.extend(f'S{s}-{i}' for s in (5,6) for i in (1,2,3))
    common = dict(run_id='generated',provenance_sha256='fake')
    (root/'provenance.json').write_text(json.dumps(dict(**common,provenance=dict(role='independent',round='C126'))))
    rows = [dict(**common,status='RUN_START'),dict(**common,status='SOURCE_SNAPSHOTS')]
    depth_ctrl = {}
    for key in ids:
        base = dict(**common,attempt_id=key,name='C126:'+key)
        rows.append(dict(**base,status='START'))
        tables,m = sample(key,cash)
        if key.startswith('CTRL'):
            depth_ctrl[key[-2:]] = m['prosadka_pct']
        elif key.startswith(('S5-','S6-')):
            m['primary_screen']['drawdown'] = m['prosadka_pct'] >= depth_ctrl[key[:2]]
        artifacts = {}
        for field, frame in tables.items():
            dest = root/f'{key}_{field}.parquet'
            frame.to_parquet(dest,index=False)
            artifacts[field] = dict(path=dest.name,rows=len(frame),sha256=sha256(dest.read_bytes()).hexdigest())
        label = 'normalized_cut_fullraw' if key.startswith('CTRL') else 'primary'
        manifest = root/(key+'.json')
        manifest.write_text(json.dumps(dict(**base, views={label:dict(artifacts=artifacts,metrics=m)})))
        rows.append(dict(**base,status='SUCCESS',manifest=manifest.name,
                         manifest_sha256=sha256(manifest.read_bytes()).hexdigest()))
    rows.append(dict(**common,status='RUN_SUCCESS'))
    (root/'lifecycle.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


def verify_log(prefix,status):
    rows = list(map(json.loads,prefix.with_suffix('.jsonl').read_text().splitlines()))
    require([r['status'] for r in rows]==['START',status],'lifecycle')
    for row in rows:
        require(datetime.fromisoformat(row['stamp']).tzinfo==timezone.utc,'UTC')
    if status=='SUCCESS':
        require(len(rows[1]['hashes'])==3 and rows[1]['books']==26,'outputs')
        for filename,digest in rows[1]['hashes'].items():
            require(sha256((prefix.parent/filename).read_bytes()).hexdigest()==digest,'output digest')
    return rows[-1]


def broken_right():
    tables,_ = sample('S5-1',False)
    tr = tables['trades']
    signals,_ = traces(tables,tr)
    evening = tables['evening']
    i = evening.index[evening.reason=='extra'][0]
    z = json.loads(evening.at[i,'stats'])
    z['s'] = str(R.date())
    evening.at[i,'stats'] = json.dumps(z)
    try:
        actions('S5-1',tables,dict(signals=signals,trades=tr),{})
    except ValueError as exc:
        require('anchor date' in str(exc),'wrong mutation failure')
    else:
        raise AssertionError('swapped OLD anchor accepted')


def examples():
    broken_right()
    dd = pd.DataFrame([(str(i),pd.Timestamp(2018,1,j+1),value)
            for i,series in enumerate(([1.,-2.,1.], [1.,-2.,1.], [1.,-2.,1.], [1.,-3.,-4.], [1.,-2.,1.]))
            for j,value in enumerate(series)],columns=['ticker','den','net'])
    dd.loc[dd.ticker=='4','net'] = [1.,-2.,.5]
    more = pd.DataFrame([('5',pd.Timestamp(2018,1,i+1),v) for i,v in enumerate([1.,-.5,.25])],columns=dd.columns)
    # Fourth day extends the last ticker's drawdown beyond the joint positive date.
    dd = pd.concat([dd,more,pd.DataFrame([('5',pd.Timestamp(2018,1,4),-1.)],columns=dd.columns)])
    dd.loc[(dd.den.dt.day==3)&(dd.ticker.isin(['0','1'])),'net'] = -1.
    require(sync_components(dd,drawdowns(dd))[0]==.25,'offsetting DD')
    ok = [20,5,20,5]
    book = dict(tr=1,X=2.,K=1.,sync_dd=-1.)
    books = {'S5-3':book,'REF118-S5':dict(tr=1,X=0.,K=.1,sync_dd=-1.)}
    fx = dict(n1=ok,n2=ok,n3={'OLDLAG-S5':ok},new=[1,1,0.,0.,0.,1.])
    decide = lambda: criteria('S5-3',books,['REF118-S5'],fx)[-1]
    require(decide()=='PASS','equal sync')
    book['sync_dd'] -= 3e-12
    require(decide()=='FAIL','worse sync')
    book['sync_dd'] = 0.
    fx['new'][5] = 2e-12
    require(decide()=='FAIL','strict residual')
    fx['n3']['OLDLAG-S5']=[20,5,19,5]
    require(decide()=='INCONCLUSIVE','variant support')


def exercise(temp,recorded):
    examples()
    for cash in (False,True):
        root = temp/('empty' if cash else 'active')
        archive(root,cash)
        prefix = root/'analiz126_check'
        recorded(prefix,root)
        verify_log(prefix,'SUCCESS')
        report = json.loads(prefix.with_suffix('.json').read_text())
        extra = json.loads((root/'analiz126_check_details.json').read_text())
        details = extra['details']
        require(sum('rights' in v for v in details.values())==22,'rights coverage')
        a = report['effects']['S5-1']
        if cash:
            require(a['new']==[0]*6 and not details['S5-1']['rights'],'cash')
        else:
            amount = log(1.02)-.001
            expected = [2,2*amount,.002,2*.1*1.5/365,amount,amount]
            require(all(abs(x-y)<1e-14 for x,y in zip(a['new'],expected)),'new money')
            require(a['n1']==[0,0,1,2] and a['n2']==[0,0,1,1],'matched support')
            require(a['n3']['PRICEUP-S5']==[0,0,1,3],'price union')
            require(details['S5-1']['raw_exits']==[['T4','2018-12-31','2019-01-01T20:00:00','2019-01-02']],'raw')
            require(details['S5-1']['rights']['2019/5/empty/+/./+BS/+BS/+BF/emptyER']==1,'blocked')
            require(details['S6-3']['rights']['2019/5/balanced/balanced/T0,T3/emptyNN/balancedNN/emptyNN/balancedEF']==1,'balanced')
            lag = report['effects']['S6-3']['split']['OLDLAG-S6']
            require(lag['common/extra/different/different'][0]==1,'changed source')
            require(a['split']['REF118-S5']['common/base/same/same'][0]==2,'base')
        try:
            recorded(prefix,root)
        except FileExistsError:
            verify_log(prefix,'SUCCESS')
        else:
            raise AssertionError('overwritten')
    (root/'REF118-S5_positions.parquet').write_bytes(b'mutation')
    failure = temp/'bad'
    try:
        recorded(failure,root)
    except ValueError as exc:
        require('SHA' in str(exc),'wrong mutation failure')
    else:
        raise AssertionError('changed file accepted')
    require('SHA' in verify_log(failure,'ERROR')['error'],'error detail')
    print('PASS synthetic active/cash, 26 books, 22 rights, 6 effects, 28 pairs, UTC, SHA, immutable')
