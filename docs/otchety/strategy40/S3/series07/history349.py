"""Audit all 860 observed books, including the 20 append-only corrections."""
import csv
import json
import sys
import numpy as np
import pandas as pd
from flow7 import HERE,SIXTH,digest,s,pin7
import history309 as old
import history149
from thresholds import stamp

parts,shifts = old.parts,old.shifts
chain,describe = old.chain,old.describe


def records():
    assert pin7.check()==40
    reserve=0
    rows = list(csv.DictReader((HERE/'RESULTS.csv').open()))
    assert len(rows)==40
    for i,r in enumerate(rows,1):
        assert int(r['round'])==i and r['plan_sha256']==digest(HERE/'PLAN.csv')
        for field in ('report','verification'):
            assert r[field+'_sha256']==digest(HERE/r[field])
        n = i+309
        log = HERE/f'log{n}.jsonl'
        entries = [json.loads(v) for v in log.read_text().splitlines()]
        folder = s.ROOT/str(n)/entries[0]['attempt']
        assert digest(folder/'journal.jsonl')==digest(log)
        assert entries[0]['event']=='START' and entries[-1]['event']=='COMPLETE'
        for attempt in (('01','02') if n in (324,327) else ('01',)):
            view = HERE/f'views{n}_{attempt}.json'
            assert digest(view)==entries[0]['files'][view.name]
            record=json.loads(view.read_text())
            assert record['number']==n and record['attempt']==attempt
            assert len(record['previews'])==len(set(record['previews']))
            reserve+=len(record['previews'])
        doc = HERE/f'out{n}.json'
        assert digest(doc)==digest(folder/'result.json')==entries[-1]['result']
        assert digest(doc) in (HERE/r['verification']).read_text()
        info = json.loads(doc.read_text())
        assert info['s4_unchanged'] and info['control_error']<=1e-12
        events = {q['name']:q['output'] for q in entries if q['event']=='PAIR_AGREES'}
        assert set(events)==set(info['ledger']) and len(events)==entries[2]['count']
        assert all(digest(folder/(k+'.npz'))==sha for k,sha in events.items())
        assert set(info['candidates'])==set('ABC')
        for k,r in info['candidates'].items():
            assert r['extended_dsr']['N']==3710+3*i+reserve
            assert r['dsr']['N']==3704+3*i
            assert r['n_sharpes']==1640+3*i and r['u6']['count']==894+3*i
            yield str(n)+k,folder/(k+'.npz'),info['ledger'][k]['main'],r
    assert reserve==1417


def collect():
    previous = old.collect()
    assert previous.to_csv(float_format='%.12g',lineterminator='\n')==(SIXTH/'CANDIDATES.csv').read_text()
    output = []
    for label,book,ledger,r in records():
        origin = label
        n = int(origin[:-1])
        c,e = [r['controls'][k] for k in ('K0','K1')]
        d,z = c['trading_delta_pp'],e['trading_delta_pp']
        metrics = r['metrics']['main']['full']
        def normalized(k,h):
            return k['equal_exposure'][h]['delta_pp']
        def stress(k):
            return min(k[t][h] for t in shifts for h in parts)
        with np.load(book) as b:
            flow = (b['main_G'][-1765:]-b['main_C'][-1765:]).mean(1)*100
            cost = b['main_C'][-1765:].sum()*100/17
            idle = int((b['main_P'][-1765:].sum(1)==0).sum())
            assert abs(flow.sum()-ledger['total_pp'])<1e-8
        output.append(dict(candidate=label,origin=origin,current=True,
                series=1+(n-70)//40,block=1+((n-70)%40)//4,targets=stamp(r),
                sufficient=not r['insufficient'],near=len(r['u6']['blocked']),
                projection=history149.hashes(book),fail='|'.join(r['fail']),**metrics,
                net=ledger['total_pp'],fee=cost,losses=flow[flow<0].sum(),cash=r['cash_pp'],
                idle=idle,joint=r['joint_loss'],closed=ledger['closed'],trimmed=ledger['without_top_5_pp'],
                delta=d['main']['full'],early=d['main']['h1'],late=d['main']['h2'],
                k1_early=z['main']['h1'],k1_late=z['main']['h2'],
                equal_early=normalized(c,'h1'),equal_late=normalized(c,'h2'),
                equal_k1_early=normalized(e,'h1'),equal_k1_late=normalized(e,'h2'),
                stress0=stress(d),stress1=stress(z),omit_year=min(c['omit_year_pp'].values()),
                omit_stock=min(c['omit_ticker_pp'].values()),q5=r['bootstrap']['q5'],
                negative=r['bootstrap']['nonpositive'],dsr=r['dsr']['dsr'],
                n=r['dsr']['N'],observed=r['n_sharpes']))
    frame = pd.DataFrame(output).set_index('candidate')
    df = pd.concat([previous,frame])
    assert len(df)==860 and df.current.sum()==840 and df[df.current].origin.nunique()==840
    return df
