"""Small hand-made C128 ledgers and audit fragments. No market imports."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import exp, log
import pandas as pd

from analiz124_check import drawdowns
from analiz124_effects_check import require
from analiz128_check_effects import criteria, REFS, s6, s5, check_history
from analiz128_check_features import MEMORY,PAIRS

W,A,B,D,F = pd.to_datetime(['2014-12-29','2018-12-27','2018-12-28','2019-01-02','2019-01-03'])
TIMES = [630,660,680,700,720,1060,1080,1100]
DATES = (W,A,B,D,F)
SYMBOLS = [f'T{i}' for i in range(17)]


def at(i):
    return DATES[i//8]+pd.Timedelta(minutes=TIMES[i%8])


def sample(key,cash):
    s5 = 'S5' in key
    rows = {k:[] for k in ('events','evening','decisions','orders','ledger','audit','prior',
                            'positions','trades','dni')}
    def event(t,idx,reason='selected',status='filled',exit_at=None,why='cap'):
        ts = at(idx)+pd.Timedelta(minutes=10)
        sid = t+'-'+str(idx)
        rows['events'].append((sid,t,ts.normalize(),ts))
        rows['decisions'].append((sid,t,ts,reason=='selected',reason))
        if reason=='selected':
            rows['orders'].append((sid,status))
            if status=='filled':
                buy = idx+1+(idx%8==5)
                campaign.append((buy,exit_at))
                rows['ledger'].append((sid,t,at(buy),'entry'))
                if exit_at is not None:
                    rows['ledger'].append((sid,t,at(exit_at),why))
    for i,t in enumerate(SYMBOLS):
        campaign = []
        prior = -(.03 if i==0 else .02)-.0005
        neutral = min(('T0','T1'),key=lambda u:sha256(f'{D.date()}|{u}'.encode()).digest())
        win = {'S5-2':'T1','REVERSE-S5':'T0','NEUTRAL-S5':neutral}.get(key)
        for j,d in enumerate(DATES):
            ev = False
            if not cash and s5 and i<2 and d in (A,D):
                ev = True
                reason = 'selected'
                if key in MEMORY:
                    sale = 16 if d==D else -1
                    rows['audit'].append((t,j*8+5,'memory',json.dumps(dict(sale=sale))))
                    if d==D and (key=='LOSS-S5' or i==0):
                        reason = 'loss'
                if key in PAIRS and i==0:
                    obj = dict(other='T1',day=str(B.date()) if d==D else '',
                               left=round(-.0305*1e12) if d==D else 0,
                               right=round(-.0205*1e12) if d==D else 0,winner=win if d==D else '')
                    rows['audit'].append((t,j*8+5,'pair',json.dumps(obj)))
                if d==D and win and t!=win:
                    reason = 'conflict'
                event(t,j*8+5,reason,exit_at=(j+1)*8)
            if not cash and not s5 and d==D and i<4:
                flag = key in ('ALL-S6','BROAD-S6','S6-1')
                buy = False
                if flag:
                    group = sorted(SYMBOLS[4:13] if i!=1 else SYMBOLS[4:12])
                    if i==1 and key!='ALL-S6':
                        status = 'narrow'
                    elif key!='S6-1':
                        status = 'immediate'
                    else:
                        status = ['recovery','narrow','cancel','expired'][i]
                    buy = status in ('recovery','immediate')
                    last = {'expired':-1,'cancel':27,'narrow':25,'immediate':25,'recovery':26}[status]
                    rows['audit'].append((t,25,'day',json.dumps(dict(group=group,last=last,status=status))))
                    if buy:
                        event(t,last,exit_at=28 if not i else 30,why='vwap' if not i else 'cap')
                if i==0:
                    ev = True
                    event(t,29,'occupied_or_closed_day' if buy else 'selected',exit_at=32)
            if not cash and i==5 and d==F:
                ev = True
                event(t,37)
                if key in MEMORY:
                    rows['audit'].append((t,37,'memory','{"sale":-1}'))
            rows['evening'].append((t,d,'accepted' if ev else 'none',ev))
        prices = [100.]*40
        for b,e in campaign:
            if b==31 and i==1:
                prices[29:] = [100.]*(len(prices)-29)
            if e is not None:
                gross = prior+.0005 if e==16 else .02 if b==27 else .01
                for index in range(e,40):
                    prices[index] *= exp(gross)
            result = log(prices[e if e is not None else -1]/prices[b])-.0005*(1+(e is not None))
            rows['trades'].append((t,at(b),at(e) if e else pd.NaT,len(rows['trades']),result))
        if key=='REF118-S5':
            for b,e in campaign:
                if e is not None:
                    net = log(prices[e]/prices[b])-.0005
                    rows['prior'].append((t,at(e).normalize(),str(round(net*1e12))))
        prev = 0
        for j,d in enumerate(DATES):
            daily,turn,ent,exposure = 0.,0,0,0
            for index in range(8*j,8*j+8):
                x = int(any(b<=index<(e or 40) for b,e in campaign))
                if i==1 and s5 and index==29 and not any(b==31 for b,e in campaign):
                    prices[index:] = [100.]*(len(prices)-index)
                p = prices[index]
                rows['positions'].append((t,at(index),float(x),p,p,0.))
                turn += abs(x-prev)
                daily += prev*log(p/prices[index-1])-.0005*abs(x-prev)
                ent += x>prev
                exposure += max(x,prev)/8
                prev = x
            rows['dni'].append((t,d,daily,turn,.0005*turn,ent,exposure))
    fields = dict(events='source_id ticker signal_date signal_time',evening='ticker day reason admitted',
                  decisions='source_id ticker decision_time selected reason',orders='source_id status',
                  ledger='source_id ticker timestamp reason',audit='ticker bar kind detail',
                  positions='ticker vremya position open close div',prior='ticker den value',
                  trades='ticker vhod vyhod trade_id rezultat',dni='ticker den net oborot komissiya vhody eksp')
    tables = {k:pd.DataFrame(v,columns=fields[k].split()) for k,v in rows.items()}
    tables['rate'] = pd.DataFrame(dict(date=DATES,rate=.1))
    tables['best5_selected'] = tables['trades'].sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True]).head(1)
    days = tables['dni'].loc[lambda g:g.den>=A]
    depth = sum(z['dd'] for z in drawdowns(days)['drawdowns'].values())*100/17
    wins = sum((g.net>0).mean() for _,g in days[days.eksp>0].groupby('ticker'))*100/17
    gates = dict(sharpe=False,measure=True,years=False,drawdown=True,without_best5=False)
    m = dict(years={str(y):0. for y in range(2015,2022)}, prosadka_pct=depth,mera=1.,
             dolya_pribylnyh_dnej_pct=wins,sharpe_ew=0.,without_best5=0.,primary_screen=gates)
    return tables,m


def archive(root,cash):
    root.mkdir()
    ids = 'CTRL-S5 CTRL-S6 REF118-S5 REF118-S6 LOSS-S5 REVERSE-S5 NEUTRAL-S5 ALL-S6 BROAD-S6 S5-1 S5-2 S6-1'.split()
    common = dict(run_id='generated',provenance_sha256='fake')
    (root/'provenance.json').write_text(json.dumps(dict(**common,provenance=dict(role='independent',round='C128'))))
    rows = [dict(**common,status='RUN_START'),dict(**common,status='SOURCE_SNAPSHOTS')]
    depth_ctrl = {}
    for key in ids:
        base = dict(**common,attempt_id=key,name='C128:'+key)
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
        require(len(rows[1]['hashes'])==3 and rows[1]['books']==12,'outputs')
        for filename,digest in rows[1]['hashes'].items():
            require(sha256((prefix.parent/filename).read_bytes()).hexdigest()==digest,'output digest')
    return rows[-1]


def examples():
    # A same-day sale through t is disqualifying. No peeking at t+10.
    k = ('T0',D)
    a = dict(first={k:(at(25),tuple('123456789'))},fills={k:('d',at(27))},closed={},occupied={'T0':set()})
    b = dict(a,fills={},closed={k:at(25)})
    require(not s6(a,b,'REF118-S6')['REF118-S6'],'sale at trigger')
    b['closed'][k] = at(25)+pd.Timedelta(minutes=10)
    require(s6(a,b,'REF118-S6')['REF118-S6']=={k},'future sale')
    b['occupied'] = {'T0':{at(25)}}
    require(not s6(a,b,'REF118-S6')['REF118-S6'],'occupied now')
    a = dict(evening={k:'selected'},fills={k:1},edges={('T0','T1',D):(B,-1,-2,'T0')})
    b = dict(evening={k:'conflict'},fills={},edges={('T0','T2',D):(B,-1,-2,'T2')})
    require(not s5(a,b,'REVERSE-S5'),'different counterparty')
    history = {q:a for q in PAIRS}
    history['REF118-S5'] = dict(prior={('T0',B):-1,('T1',B):-2,('T0',D):0,('T1',D):0})
    check_history(history)
    history['REF118-S5']['prior']['T0',B] = -3
    try:
        check_history(history)
    except ValueError as exc:
        require('prior mismatch' in str(exc),'wrong mutation')
    else:
        raise AssertionError('accepted changed prior')
    population = [(str(i%5),y+pd.Timedelta(days=i)) for y in (A-pd.Timedelta(days=30),D) for i in range(20)]
    name = 'S5-1'
    groups = {r:population for r in REFS[name]}
    groups['SAME'] = []
    books = {r:dict(X=1.,K=1.,tr=1,sync_dd=-1.) for r in REFS[name]}
    data = {r:dict(metrics=dict(prosadka_pct=-1.,dolya_pribylnyh_dnej_pct=50.)) for r in REFS[name]}
    books[name] = dict(X=2.,K=2.,tr=1,sync_dd=-1.)
    data[name] = dict(metrics=dict(prosadka_pct=-.5,dolya_pribylnyh_dnej_pct=51.))
    test = lambda: criteria(name,groups,books,data)[2]
    require(test()=='PASS','SAME must not constrain support')
    books[name]['sync_dd'] -= 3e-12
    require(test()=='FAIL','sync gate')
    groups['LOSS-S5'] = population[:-1]
    require(test()=='INCONCLUSIVE','one date short')


def exercise(temp,recorded):
    examples()
    for cash in (False,True):
        root = temp/('empty' if cash else 'active')
        archive(root,cash)
        prefix = root/'analiz128_check'
        recorded(prefix,root)
        verify_log(prefix,'SUCCESS')
        fx = json.loads(prefix.with_suffix('.json').read_text())['effects']
        extra = json.loads((root/'analiz128_check_details.json').read_text())
        data = extra['details']
        require(sum('features' in q for q in data.values())==10,'features coverage')
        if cash:
            require(not any(q.get('features') for q in data.values()),'no features')
        else:
            mem = fx['S5-1']['support']
            require(mem['LOSS-S5']==mem['SAME']==[['T1','2019-01-02']],'same warning')
            require(mem['REF118-S5']==[['T0','2019-01-02']],'memory rejection')
            require(len(fx['S5-2']['support']['REVERSE-S5'])==2,'opposite winners')
            pair = data['S5-2']['features']
            require(pair['pair/5/y']==pair['pair/-1/n']==pair['batch/2/1']==1,'conflict ages')
            require(pair['degree/1']==2 and pair['degree/0']==3,'degree')
            require(data['LOSS-S5']['features']['memory/5/loss']==2,'days elapsed')
            day = fx['S6-1']
            require(day['support']['BOTH']==[['T0','2019-01-02']],'waiting')
            require(day['support']['NARROW']==[['T1','2019-01-02']],'not broad')
            require(day['split']['ALL-S6']['-/d/direct'][0]==3,'direct')
            require(day['split']['REF118-S6']['d/e/diff'][0]==1,'displaced evening')
            require(day['split']['BROAD-S6']['d/d/diff'][7]==1,'removed winner')
            amounts = data['S6-1']['features']['money/d/vwap']
            expected = [1,.019,.001,5*.1*(2/8)/365,0.]
            require(all(abs(x-y)<1e-14 for x,y in zip(amounts,expected)),'fees, calendar, residual')
            require(data['S6-1']['features']['money/e/open'][0]==1,'right edge')
            require(data['ALL-S6']['features']['money/d/cap'][0]==3,'cap reason')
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
    print('PASS synthetic active/cash, 12 books, 10 features, 3 effects, 11 pairs, UTC, SHA, immutable')
