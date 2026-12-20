"""C131 selected inputs. This module has no historical launcher."""
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from envelope import KRUGI, ROLES, SYMBOLS, TEMP, require, sha

DIAP = KRUGI.parents[3]
sys.path[:0] = [str(KRUGI),str(DIAP/'scripts/diap')]
from step_projection import nominal_table, bounded_rate
from c102_provenance import digest
from c103_units import adjust_bars, adjust_dividends, load_actions as units
from c104_artifacts import canonical
from c105_inputs import assemble_views
import c105_rates as rates
from c105_savedrates import KEYS
from c110_spec import SOURCE_FIELDS
from c124_reference import PINS
from c131_budget import checked_bytes, parse_entry, regular
from s5_1734_r_artifacts import digest as selected_digest
from s5_1734_r_independent_inputs import selected_schema

START = pd.Timestamp('2014-01-01')
END = pd.Timestamp('2021-12-30')
STOP = END+pd.Timedelta(days=1)
RATE = 'rate_base_nominal'
REF = 'C118:S6-1'
IMPORTED = ('rate','index_bars','index_days','dividends')
ALL_KEYS = {*('M10_'+t for t in SYMBOLS),*IMPORTED,'goals'}


def signed(path, pin):
    raw = checked_bytes(path)
    require(sha(raw)==pin,'evidence SHA '+path.name)
    return raw


def select_manifest(raw):
    """Project only authenticated fields. Never decode metrics, old trades or position descriptors."""
    # The canonical writer emits one object, without repeated keys. Skip excluded values as tokens.
    policy = dict.fromkeys(('name','strategy','attempt_id','run_id','provenance_sha256'))
    policy['views'] = {'primary':{'metadata':{'rate_evidence_schema':{RATE:None},
            'rate_view_proof':None,'rate_view_id':None},'artifacts':{'c105_'+RATE:None}}}
    text = raw.decode()
    decoder = json.JSONDecoder()
    token = re.compile(r'"(?:[^"\\]|\\.)*"|[{}\[\],:]|[^"{}\[\],:\s]+')
    tokens = iter(token.finditer(text))

    def extract(mask):
        head = next(tokens)
        if mask is None or mask is False:
            depth = int(head[0] in ('{','['))
            end = head
            while depth:
                end = next(tokens)
                depth += int(end[0] in ('{','['))-int(end[0] in ('}',']'))
            if mask is None:
                obj = text[head.start():end.end()]
                return parse_entry(obj) if head[0]=='{' else decoder.decode(obj)
            return
        require(head[0]=='{','expected manifest object')
        result, names = {}, set()
        for key in tokens:
            if key[0]=='}':
                break
            if key[0]==',':
                key = next(tokens)
            field = decoder.decode(key[0])
            require(field not in names and next(tokens)[0]==':','manifest field')
            names.add(field)
            value = extract(mask.get(field,False))
            if field in mask:
                result[field] = value
        require(set(result)==set(mask),'manifest missing fields')
        return result

    result = extract(policy)
    require(next(tokens,None) is None,'manifest trailing data')
    return result


def authenticate(path,role,pins):
    require(role in ROLES,'unknown role')
    proof = parse_entry(signed(path/'provenance.json',pins[0]))
    journal = list(map(parse_entry,signed(path/'lifecycle.jsonl',pins[1]).splitlines()))
    prov = proof['provenance']
    require(prov['role']==role and prov['round']=='C118' and
            sha(canonical(prov).encode())==proof['provenance_sha256'],'C118 provenance')
    events = [e for e in journal if e['name']==REF]
    require([e['status'] for e in events]==['START','SUCCESS'],'C118 entry sequence')
    a,z = events
    identity = {k:a[k] for k in ('attempt_id','name','strategy','provenance_sha256','run_id')}
    require(all(z[k]==v for k,v in identity.items()) and identity['strategy']=='S6'
            and all(a[k]==proof[k] for k in ('run_id','provenance_sha256'))
            and re.fullmatch('[a-f0-9]{32}',a['attempt_id']),'C118 binding')
    folder = 'id_'+REF.encode().hex()+'_'+a['attempt_id']
    require(z['manifest']==folder+'/manifest.json','C118 path')
    require(checked_bytes(path/folder/'START.json')==(canonical(a)+'\n').encode(),'C118 START binding')
    raw = signed(path/z['manifest'],z['manifest_sha256'])
    item = select_manifest(raw)
    require(all(item[k]==v for k,v in identity.items()),'C118 manifest binding')
    return prov, item['views']['primary'], folder, z['manifest_sha256']


def nominal(path, role, pins, calendar):
    prov, view, folder, seal = authenticate(path,role,pins)
    meta = view['metadata']
    facts = rates.proof()
    require(meta['rate_view_id']==rates.VIEW and meta['rate_view_proof']==facts and
            prov['rate_view']==dict(facts,selected_hashes={k:prov['selected_sources'][k] for k in KEYS}),
            'nominal source facts')
    rc = view['artifacts']['c105_'+RATE]
    require(rc['path']==folder+'/primary/c105_rate_base_nominal.parquet','rate path')
    schema = meta['rate_evidence_schema'][RATE]
    steps = nominal_table(calendar,rc,schema,folder)
    require(str(steps.dtype)==schema['dtype']=='float64' and len(steps)>0 and steps.index[0]==START
            and steps.index.max()<=END and digest(steps)==schema['sha256']==prov['selected_sources'][RATE],
            'nominal source SHA')
    require(np.array_equal(steps.reindex(calendar.index,method='ffill').to_numpy().view('uint64'),
                           calendar.to_numpy().view('uint64')),'nominal calendar mismatch')
    return steps,prov,seal


def selected(root,pins):
    doc = parse_entry(signed(root/'inputs.json',pins[0]))
    require(doc==parse_entry(signed(root/'selected/manifest.json',pins[1])),'1734 manifest')
    refs, proof = doc['selected_refs'],doc['input_proof']
    require(set(doc)=={'selected_refs','input_proof'} and set(refs)==ALL_KEYS and
            set(proof)=={'selected_sha256','market_sha256','inputs'} and
            re.fullmatch('[0-9a-f]{64}',proof['market_sha256']) and
            proof['selected_sha256']=={k:v['selected_sha256'] for k,v in refs.items() if k!='goals'},
            '1734 inventory')
    result = {}
    for key in IMPORTED:
        ref = refs[key]
        require(ref['path']==f'selected/{key}.parquet','1734 path')
        data = signed(root/ref['path'],ref['sha256'])
        if key=='rate':
            require(re.fullmatch('[a-f0-9]{64}',ref['selected_sha256'])
                    and proof['inputs']['rate']['selected_rate_sha256']==ref['selected_sha256'],
                    '1734 rate evidence')
            result[key] = bounded_rate(data,ref['schema'])
            continue
        value = pd.read_parquet(BytesIO(data))
        if key!='dividends':
            require(list(value)==['__series_value__'],'Series wrapper')
            value = value.iloc[:,0].rename(ref['schema']['name'])
        require(ref['schema']==selected_schema(value) and selected_digest(value)==ref['selected_sha256'],
                '1734 selected digest')
        result[key] = value
    return result


def read_prices(path):
    item = regular(path)
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),'rb') as stream:
        require(os.path.samestat(item,os.fstat(stream.fileno())),'M10 path')
        frame = pq.read_table(stream,columns=['timestamp','open','high','low','close','volume'],
                              filters=[('timestamp','>=',START),('timestamp','<',STOP)]).to_pandas()
    end = regular(path)
    require(os.path.samestat(item,end) and item.st_mtime_ns==end.st_mtime_ns and
            item.st_size==end.st_size,'M10 source changed')
    return frame.rename(columns={'timestamp':'vremya'})


def validate_clock(index, key, *, lower=None):
    require(isinstance(index,pd.DatetimeIndex) and len(index)>0 and index.tz is None
            and index.is_monotonic_increasing and index.is_unique and not index.hasnans
            and index[-1]<STOP and (lower is None or index[0]>=lower),'invalid calendar '+key)


def bars_panel(folder):
    pieces = []
    for ticker in SYMBOLS:
        frame = read_prices(folder/(ticker+'.parquet'))
        ts = pd.DatetimeIndex(frame.vremya)
        validate_clock(ts,ticker,lower=START)
        require((np.diff(ts.as_unit('ns').asi8)>=600_000_000_000).all()
                and ts[-1]+pd.Timedelta(minutes=10)<=STOP
                and set(ts.year)==set(range(2014,2022)),'M10 overlap or missing year '+ticker)
        require(np.isfinite(frame.iloc[:,1:].to_numpy(float)).all() and (frame.volume>=0).all()
                and (frame.low>0).all() and (frame.low<=frame[['open','close']].min(axis=1)).all()
                and (frame.high>=frame[['open','close']].max(axis=1)).all(),'OHLCV '+ticker)
        frame.insert(0,'ticker',ticker)
        pieces.append(frame)
    return pd.concat(pieces,ignore_index=True)


def validate_frame(market, mode):
    frames,grid,days = market['bary'],market['setka'],market['dni']
    require(market['bumagi']==SYMBOLS and set(frames)==set(SYMBOLS),'market symbols')
    validate_clock(grid,mode,lower=START)
    require(days.equals(grid.normalize().unique()) and np.isfinite(market['stavka'].reindex(days)).all(),
            'financial calendar')
    seen = np.zeros(len(grid),bool)
    for symbol,b in frames.items():
        ts = pd.DatetimeIndex(b.vremya)
        validate_clock(ts,symbol,lower=START)
        require(set(ts.year)==set(range(2014,2022)) and (np.diff(ts.as_unit('ns').asi8)>=600_000_000_000).all()
                and b.columns.is_unique and np.isfinite(b['div']).all()
                and b.zapret_div.dtype==bool,'ticker frame')
        if mode!='full':
            require(((ts.weekday<5)&(ts.hour>=10)&(ts.hour<19)).all(),'STANDARD interval')
        idx = grid.get_indexer(ts)
        require((idx>=0).all() and np.array_equal(b.i_setki,idx) and
                np.array_equal(b.i_dnya,days.get_indexer(ts.normalize())) and
                ts.normalize().equals(pd.DatetimeIndex(b.den)),'ticker index')
        seen[idx] = True
    require(seen.all(),'invented grid time')


def assemble(raw, aux, steps):
    """Pure c105 assembly, no access to the original mixed text readers."""
    import c_dannye as data
    import c_dividendy as cash
    for key in ('index_days','index_bars'):
        validate_clock(aux[key].index,key)
        require(np.isfinite(aux[key]).all(),'index values')
    ix = aux['index_bars']
    require(((ix.index.hour>=10)&(ix.index.hour<19)&(ix.index.weekday<5)).all()
            and ix.groupby(ix.index.normalize()).last().equals(aux['index_days']),'index derivation')
    div = aux['dividends']
    require(list(div)==['ticker','last_cum','dps'] and not div.isna().any().any()
            and div.last_cum.dt.tz is None and (div.last_cum<=END).all() and np.isfinite(div.dps).all()
            and div.equals(div.sort_values(['ticker','last_cum']).reset_index(drop=True)),'dividends')
    # The 1734 archive persists an explicit int64 index. c105_inputs resets
    # to RangeIndex after stable ordering. Verify all labels before restoring the type.
    require(div.index.name is None and div.index.equals(pd.RangeIndex(len(div))),'dividend labels')
    div = div.reset_index(drop=True)
    actions = units()
    norm = pd.concat([adjust_bars(p,t,actions) for t,p in raw.groupby('ticker',sort=True)],ignore_index=True)
    require(len(actions)==1 and actions[0]['ticker']=='IRAO'
            and actions[0]['effective_timestamp_moscow']=='2015-01-20 00:00:00'
            and actions[0]['price_divisor']==100,'IRAO facts')
    adjusted = adjust_dividends(div,actions)
    src = dict(original_raw=raw,normalized_raw=norm,unit_actions=actions,
               original_dividends=div,normalized_dividends=adjusted,
               rate_base_nominal=steps,rate_adjusted_nominal=rates.adjust_nominal(steps),
               rate_actions=rates.load_actions(),rate_view_proof=rates.proof(),
               index_days=aux['index_days'],index_bars=ix)
    views = assemble_views(src,data,cash,END)
    for mode,market in zip(('full','standard','original'),views[:3]):
        validate_frame(market,mode)
    return views


def fingerprints(views):
    return dict(selected_sources={k:digest(x) for k,x in views[3].items()},
                candidate_raw_digest=digest({t:b[list(SOURCE_FIELDS)] for t,b in views[0]['bary'].items()}),
                **{k:digest({a:b for a,b in market.items() if a!='klyuch'}) for k,market in
                   zip(('full_market','standard_market','original_standard_market'),views[:3])})


def recover_inputs(base, role, fixture_pins=None, aux_pins=None):
    """The public boundary accepts *only* generated trees with explicit generated pins."""
    require(base.resolve(strict=True)==base and TEMP in base.parents and base.name=='generated'
            and fixture_pins is not None and tuple(fixture_pins) not in PINS.values(),'generated only')
    aux = selected(base/'1734',aux_pins)
    steps, proof, seal = nominal(base/role,role,fixture_pins,aux['rate'])
    from c131_generated import _descriptors
    require(proof['control_descriptors']==_descriptors(),'generated control identity')
    views = assemble(bars_panel(base/'M10'),aux,steps)
    fx = fingerprints(views)
    require(all(proof[k]==v for k,v in fx.items()),'C118 selected sources mismatch')
    return views, fx, seal
