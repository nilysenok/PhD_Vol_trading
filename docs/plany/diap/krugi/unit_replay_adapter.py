"""Fixed 18-rule unit replay: pure execution adapters, no market reads.

Indicator context includes 2014. Real campaigns start in 2015; legacy
controls instead discard complete virtual aggregate series begun in 2014.
"""
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/diap'))
import c_dvizhok as E
import c_ispolnenie as I
import c_portfel as CP
import c_variant as V
from c103_inputs import cut_warmup as legacy_cut

START = pd.Timestamp('2015-01-01')
MODULES = {'C100':'c100_signals','C101':'c101_signals','C102':'c102_lifecycle'}


def lifecycle(bars,name,parameter):
    """Frozen C102 loop; only its real-state starting boundary is new."""
    import c102_lifecycle as L
    b,d = L.context(bars)
    position,ledger,campaigns = np.zeros(len(b)),[],[]
    st = dict(x=0.,cap=None,s=None,campaign=0,closed_day=None,signal_day=None)
    current_day,pending,anchor = None,None,L.fresh_day()
    ban = b.get('zapret_div',pd.Series(False,index=b.index)).to_numpy(bool)
    columns = b[['vremya','den','close','high','low','vplus']]
    for i,(t,day,c,h,l,v) in enumerate(columns.itertuples(index=False,name=None)):
        if t<START:
            continue
        if day!=current_day:
            current_day,anchor = day,L.fresh_day()
            daily = d.loc[day]
        L.fill(st,pending,i,t,day,ban[i],ledger,campaigns)
        pending = None
        position[i] = st['x']
        if v>0:
            pending = L.decide(st,anchor,daily,name,parameter,i,t,c,(h+l+c)/3,v)
        else:
            anchor['previous_c'] = c
            anchor['previous_v'] = anchor['sp']/anchor['sv'] if anchor['sv'] else np.nan
    keys = ['bar','signal_bar','timestamp','old_x','x','delta_x','fee','reason','campaign','cap']
    return dict(position=position,signal=None,
        ledger=pd.DataFrame(ledger,columns=keys),campaigns=campaigns)


def centre(bars,rule_id,descriptor=None):
    """One fixed per-ticker path; no parameter override without descriptor."""
    card,name = rule_id.split(':')
    module = importlib.import_module(MODULES[card])
    parameter = module.CENTRES[name]
    if descriptor is not None:
        if descriptor['id']!=rule_id or descriptor['parameter']!=parameter:
            raise ValueError('Frozen descriptor mismatch')
    if card=='C102':
        return lifecycle(bars,name,parameter)
    raw = module.signals(bars,name,parameter)
    allowed = np.asarray(raw,bool)&(pd.to_datetime(bars.vremya)>=START).to_numpy()
    pos = module.execute(bars,allowed,name[:2])
    return dict(position=pos,signal=allowed,ledger=pd.DataFrame(),campaigns=[])


def trades(market,positions):
    codes = {t:np.zeros(len(p),np.int8) for t,p in positions.items()}
    return I.sdelki_iz_pozicij(market['bary'],positions,codes)


def book(market,positions):
    E._plecho(market,positions)
    days,events = [],[]
    for ticker,b in market['bary'].items():
        frame = I.v_dni(b,positions[ticker])
        frame.insert(0,'ticker',ticker)
        days.append(frame)
        events.append(pd.DataFrame(dict(ticker=ticker,vremya=b.vremya,poz=positions[ticker])))
    return dict(dni=pd.concat(days,ignore_index=True),
        sdelki=trades(market,positions),events=pd.concat(events,ignore_index=True),
        positions=positions)


def central(market,descriptor):
    paths = {t:centre(b,descriptor['id'],descriptor) for t,b in market['bary'].items()}
    result = book(market,{t:p['position'] for t,p in paths.items()})
    result['paths'] = paths
    return result


def control(market,strategy,description):
    """Preserve weighted child trade contract while netting aggregate fees."""
    op = V.normalizovat(description)
    if op['strategiya']!=strategy or op['razmer']!=1.:
        raise ValueError('Control must retain strategy and fixed size one')
    children = CP.uchastniki(op) if op.get('portfel') is not None else [op]
    virtual = [E._odin(market,child) for child in children]
    aggregate,_,original_service = CP.slozhit(
        [(*path,CP.hash_kanona(child)) for path,child in zip(virtual,children)],1.)
    positions = {t:legacy_cut(p,market['bary'][t].vremya) for t,p in aggregate.items()}
    masks = {t:(p!=0)&(positions[t]!=0) for t,p in aggregate.items()}
    components = []
    for (child_positions,_,table),child in zip(virtual,children):
        gated = {t:np.where(masks[t],p,0.) for t,p in child_positions.items()}
        components.append((gated,trades(market,gated),table,CP.hash_kanona(child)))
    rebuilt,child_trades,service = CP.slozhit(components,1.)
    for ticker in positions:
        if not np.allclose(rebuilt[ticker],positions[ticker],rtol=0,atol=1e-14):
            raise ValueError('Component positions differ from causal aggregate cut')
    result = book(market,positions)
    result['sdelki'] = child_trades
    result['component_positions'] = [c[0] for c in components]
    result['service'] = dict(service,virtual_components=original_service['portfel'])
    gross_difference = float(child_trades.rezultat.sum()-result['dni'].net.sum())
    result['service']['child_minus_aggregate_net'] = gross_difference
    residual = gross_difference+service['vzaimozachet']
    result['service']['reconciliation_residual'] = residual
    if not abs(residual)<1e-9:
        raise ValueError(f'Component net/rebate reconciliation failed: {residual}')
    return result
