"""Small hand-made C130 ledgers and audit fragments. No market imports."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import exp, log
import pandas as pd

from analiz124_check import drawdowns
from analiz124_effects_check import require
from analiz130_check_effects import criteria, REFS, direct
from analiz130_check_features import flow,skew,actions

POP = {'REF118-S5':[0,2],'HOME-S5':[0,1,2,3],'PRICE-S5':[0,1,2],
       'SIZE-S5':[0,1,3],'TOTAL-S5':[0,2],'S5-1':[0,1],
       'UP-S6':[0,1,2,3,4],'ORDER-S6':[0,1,2,3],'BIG-S6':[2,3],
       'COUNT-S6':[1,2],'S6-1':[0,1],
       'DISCOUNT-S6':[5,6,7,8],'MAJ-S6':[6,7],'S6-2':[5,6]}

W,A,B,D,F = pd.to_datetime(['2014-12-29','2018-12-27','2018-12-28','2019-01-02','2019-01-03'])
TIMES = [630,660,770,780,800,1060,1080,1100]
DATES = (W,A,B,D,F)
SYMBOLS = [f'T{i}' for i in range(17)]


def at(i):
    return DATES[i//8]+pd.Timedelta(minutes=TIMES[i%8])


def sample(key,cash):
    s5 = 'S5' in key
    rows = {k:[] for k in ('events','evening','decisions','orders','ledger','audit',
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
        pivot = s5 and key in POP and key!='REF118-S5'
        for j,d in enumerate(DATES):
            trigger = not cash and i in POP.get(key,[]) and d in (A,D)
            if pivot:
                rows['audit'].append((t,j*8+5,'pivot',json.dumps(dict(yes=trigger))))
            if not s5 and key in POP:
                peers = sorted(set(SYMBOLS)-{t})
                score = .75 if i in (5,6) else .25
                count = 10 if i in (6,7) else 6
                obj = dict(yes=trigger,up=[1 if i in (1,2) else 3,(1. if i<2 else 3.).hex(),2.],
                           down=[2,(2.).hex(),1.],peers=[[p,score.hex(),r<count] for r,p in enumerate(peers)])
                rows['audit'].append((t,j*8+2,'day',json.dumps(obj)))
            ev = trigger if s5 else (not cash and d in (A,D) and i in (0,5))
            if not s5 and trigger:
                event(t,j*8+2,exit_at=j*8+6)
            if not cash and not s5 and i==10 and d==F:
                ev = True
            if ev:
                reason = 'occupied_or_closed_day' if trigger and not s5 else 'selected'
                event(t,j*8+5,reason,exit_at=(j+1)*8 if d!=F else None)
            if not pivot:
                rows['evening'].append((t,d,'accepted' if ev else 'none',ev))
        prices = [100.]*40
        for b,e in campaign:
            if e is not None:
                gross = -.03 if e==16 else .02 if b==27 else .01
                for index in range(e,40):
                    prices[index] *= exp(gross)
            result = log(prices[e if e is not None else -1]/prices[b])-.0005*(1+(e is not None))
            rows['trades'].append((t,at(b),at(e) if e else pd.NaT,len(rows['trades']),result))
        prev = 0
        for j,d in enumerate(DATES):
            daily,turn,ent,exposure = 0.,0,0,0
            for index in range(8*j,8*j+8):
                x = int(any(b<=index<(e or 40) for b,e in campaign))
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
                  positions='ticker vremya position open close div',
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
    ids = ('CTRL-S5 CTRL-S6 REF118-S5 REF118-S6 HOME-S5 PRICE-S5 SIZE-S5 TOTAL-S5 '
           'UP-S6 ORDER-S6 BIG-S6 COUNT-S6 DISCOUNT-S6 MAJ-S6 S5-1 S6-1 S6-2').split()
    common = dict(run_id='generated',provenance_sha256='fake')
    (root/'provenance.json').write_text(json.dumps(dict(**common,provenance=dict(role='independent',round='C130'))))
    rows = [dict(**common,status='RUN_START'),dict(**common,status='SOURCE_SNAPSHOTS')]
    depth_ctrl = {}
    for key in ids:
        base = dict(**common,attempt_id=key,name='C130:'+key)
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
        require(len(rows[1]['hashes'])==3 and rows[1]['books']==17,'outputs')
        for filename,digest in rows[1]['hashes'].items():
            require(sha256((prefix.parent/filename).read_bytes()).hexdigest()==digest,'output digest')
    return rows[-1]


def examples():
    # One missing fill on identical raw signals and one blocked difference.
    a = dict(new={0,1,3},signal={0,1,3},busy={2})
    b = dict(new={2},signal={0,2},busy={1})
    require(direct(a,b,'TOTAL-S5')=={'TOTAL-S5/a':{3},'TOTAL-S5/b':set()},'direct')
    require(flow(dict(up=[1,1.0.hex()],down=[1,1.0.hex()]))=='flow/0/0','tie counts')
    peers = [[t,(.5).hex(),i<5] for i,t in enumerate(sorted(SYMBOLS)[:10])]
    require(skew(peers)=='skew/0/0','tie votes')
    population = [(str(i%5),y+pd.Timedelta(days=i)) for y in (A-pd.Timedelta(days=30),D) for i in range(20)]
    name = 'S6-2'
    groups = {r:population for r in ('SELF','DISCOUNT-S6/b','MAJ-S6/a','MAJ-S6/b','REF118-S6/a')}
    books = {r:dict(X=1.,K=1.,tr=1,sync_dd=-1.) for r in REFS[name]}
    data = {r:dict(metrics=dict(prosadka_pct=-1.),fills={0:('d',A,1.,1.,1.)}) for r in REFS[name]}
    books[name] = dict(X=2.,K=2.,tr=1,sync_dd=-1.)
    data[name] = dict(metrics=dict(prosadka_pct=-1.),fills={0:('d',A,2.,2.,2.)})
    test = lambda: criteria(name,groups,books,data)[2]
    require(test()=='PASS','equal DD')
    data['MAJ-S6']['fills'] = {}
    require(test()=='FAIL','empty day control')
    groups['MAJ-S6/b'] = population[:-1]
    require(test()=='INCONCLUSIVE','one direction missing')


def exercise(temp,recorded):
    examples()
    for cash in (False,True):
        root = temp/('empty' if cash else 'active')
        archive(root,cash)
        prefix = root/'analiz130_check'
        recorded(prefix,root)
        verify_log(prefix,'SUCCESS')
        fx = json.loads(prefix.with_suffix('.json').read_text())['effects']
        extra = json.loads((root/'analiz130_check_details.json').read_text())
        data = extra['details']
        require(sum('features' in q for q in data.values())==15,'features coverage')
        if cash:
            require(all(not pop for v in fx.values() for pop in v['support'].values()),'cash')
        else:
            require(len(fx['S6-1']['support']['SELF'])==4,'new buys')
            require(len(fx['S5-1']['support']['TOTAL-S5/b'])==2,'control buys')
            require(len(fx['S5-1']['support']['TOTAL-S5/a'])==2,'candidate buys')
            require(fx['S6-1']['split']['REF118-S6']['d/e/direct'][0]==2,'evening replacement')
            require(fx['S6-2']['split']['MAJ-S6']['-/d/direct'][0]==2,'missing day')
            require(fx['S6-1']['split']['BIG-S6']['d/-/direct'][0]==2,'added day')
            require(data['S6-2']['features']['batch/2']==2,'concurrency')
            require(data['S5-1']['features']['dd_stage'][1]<0,'later day DD')
            for i in (0,1):
                for j in (0,1):
                    require(data['DISCOUNT-S6']['features'][f'skew/{i}/{j}']==2,'states')
                    require(data['ORDER-S6']['features'][f'flow/{2*i-1}/{2*j-1}']==2,'flow')
            require(data['S6-1']['features']['money/e/open'][0]==1,'right edge')
            amounts = data['S6-1']['features']['money/d/cap']
            expected = [4,.046,.004,.1*2*(4/8)*(1+5)/365,.027]
            require(all(abs(x-y)<1e-14 for x,y in zip(amounts,expected)),'fees, calendar, residual')
            require(data['S6-1']['reasons']['2018']['decisions']['occupied_or_closed_day']==1,'blocked')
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
    print('PASS synthetic active/cash, 17 books, 15 features, 3 effects, 16 pairs, UTC, SHA, immutable')
