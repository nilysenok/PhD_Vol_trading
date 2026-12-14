"""Small hand-made C124 files, no market loaders or policy imports."""
from hashlib import sha256
import json
from math import log

import pandas as pd

from analiz124_effects_check import support, pair, protection_effect

START = pd.Timestamp('2018-12-28')
END = pd.Timestamp('2019-01-03')
DAYS = (pd.Timestamp('2014-12-29'), START, END)
BUY = START+pd.Timedelta(hours=18,minutes=20)
SELL = START+pd.Timedelta(hours=18,minutes=40)
OPEN = END+pd.Timedelta(hours=10)


def fake(key):
    short = key.endswith('-3') or key.startswith('UNCOND')
    early = key.endswith('-1') or key.startswith('EARLY')
    swap = key.endswith('-2') or key.startswith('NEUTRAL')
    ticker = 'T2' if key.startswith('NEUTRAL') else 'T1' if swap else 'T0'
    route = 'EARLY' if early else 'SWAP' if swap else 'NIGHT'
    first = START+pd.Timedelta(hours=12) if early else BUY
    last = START+pd.Timedelta(hours=17) if early else SELL if short else OPEN
    on = last == OPEN
    jump = log(1.02)
    pos, days = [], []
    for i in range(17):
        t = 'T'+str(i)
        active = t == ticker
        for time in (DAYS[0],START+pd.Timedelta(hours=12),START+pd.Timedelta(hours=17),BUY,SELL,OPEN):
            price = 102 if time == OPEN else 100
            pos.append((t,time,float(active and first <= time < last),price,price,0.))
        for d in DAYS:
            hits = int(active and d == START)
            delta = hits+int(active and d == last.normalize())
            net = jump*int(active and d == END and on)-.0005*delta
            exposure = hits*(.5 if on else .25)+int(active and on and d == END)
            days.append((t,d,net,delta,.0005*delta,hits,exposure))
    trades = pd.DataFrame([dict(ticker=ticker,vhod=first,vyhod=last,trade_id=1,
                                rezultat=jump*int(on)-.001)])
    probes = []
    if short:
        witness = dict(own='9/10',g={'T'+str(i): '1' for i in range(1,9)})
        probes.append((ticker,SELL,'protection','sell',json.dumps(witness)))
    if swap:
        witness = dict(out='T0',add=ticker,P={'T1':[],'T2':[]})
        probes.append(('*',START,'rotation','swap',json.dumps(witness)))
    tables = dict(positions=pd.DataFrame(pos,columns='ticker vremya position open close div'.split()),
                  dni=pd.DataFrame(days,columns='ticker den net oborot komissiya vhody eksp'.split()),
                  rate=pd.DataFrame(dict(date=DAYS,rate=[.1]*3)), trades=trades,best5_selected=trades,
                  ledger=pd.DataFrame([(ticker,first,'entry',route),
                                       (ticker,last,'early_exit' if short else 'cap',route)],
                                      columns='ticker timestamp reason route'.split()),
                  probes=pd.DataFrame(probes,columns='ticker timestamp kind reason witness'.split()),
                  orders=pd.DataFrame([(first,route,'filled')],columns='decision_time route status'.split()),
                  decisions=pd.DataFrame([(first,route,'selected')],columns='decision_time route reason'.split()))
    gates = dict(sharpe=False,measure=True,years=False,drawdown=True,without_best5=False)
    m = dict(years={str(y):0. for y in range(2015,2022)}, prosadka_pct=0., mera=1.,
             sharpe_ew=0.,without_best5=0.,primary_screen=gates)
    return tables,m


def archive(root):
    ids = [f'{p}-S{s}' for p in ('CTRL','REF118','EARLY','NOPEER','NEUTRAL','UNCOND') for s in (5,6)]
    ids.extend(f'S{s}-{i}' for s in (5,6) for i in (1,2,3))
    common = dict(run_id='generated',provenance_sha256='fake')
    (root/'provenance.json').write_text(json.dumps(dict(**common,provenance=dict(role='independent',round='C124'))))
    rows = [dict(**common,status='RUN_START'), dict(**common,status='SOURCE_SNAPSHOTS')]
    for key in ids:
        base = dict(**common,attempt_id=key,name='C124:'+key)
        rows.append(dict(**base,status='START'))
        tables,m = fake(key)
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


def exercise(root, derive, publish):
    archive(root)
    report, details = derive(root)
    assert len(report['books']) == 18 and len(report['effects']) == 6
    for s in ('S5','S6'):
        a, b, c = [report['effects'][s+'-'+str(i)] for i in (1,2,3)]
        assert a['n1'] == a['n2'] == b['n1'] == b['n2'] == c['n1'] == [1,1,0,0]
        assert c['n2'] == [0]*4
        assert abs(a['early_X']+.001+.025/365) < 1e-14 and b['replaced_net'] == 0.
        assert abs(c['prevented']+log(1.02)) < 1e-14 and abs(c['gap_ref']-log(1.02)) < 1e-14
        assert details['comparisons'][s+'-2']['analysis']['distinct_P'] == 1
        ref = report['books']['REF118-'+s]
        assert ref['K'] == 0 and abs(ref['X']-log(1.02)+.001+.65/365) < 1e-14
    assert support({('x',END),('y',END),('x',START)}) == [1,1,1,2]
    empty = fake('S5-1')[0]['trades'].iloc[:0].assign(rest=0.)
    assert all(v['n']==0 for v in pair(empty,empty).values())
    # Same UNCOND sale, now the conditional book carries. No matching REF.
    cond = fake('REF118-S5')[0]
    cond['carried'] = {('T0',BUY): log(1.02)}
    n1,n2,info = protection_effect(cond,dict(carried={},trades=empty),fake('UNCOND-S5')[0],{})
    assert not n1 and n2 == {('T0',BUY)}
    fill = fake('S5-3')[0]
    fill['ledger'] = fill['ledger'].iloc[:1]
    fill['carried'] = {}
    assert protection_effect(fill,cond,fake('UNCOND-S5')[0],{})[2]['policy']['sell_unfilled'] == 1
    assert len(publish(root/'out',report,details)) == 3
    try:
        publish(root/'out',report,details)
    except FileExistsError:
        pass
    else:
        raise AssertionError('overwrite')
    (root/'REF118-S5_positions.parquet').write_bytes(b'changed')
    try:
        derive(root)
    except ValueError as exc:
        assert 'SHA' in str(exc)
    else:
        raise AssertionError('mutant')
    print('PASS synthetic 18/6, support, attribution, immutability, SHA rejection')
