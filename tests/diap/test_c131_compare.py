"""Small generated comparison inputs. No strategy, files or historical loader."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c131_compare as c

DATE = pd.Timestamp('2018-01-03')
T = c.ID[-1]


def blank(spec):
    return pd.DataFrame(columns=spec.replace(':',' ').split())


def make_view(policy,side,index=0):
    ctrl = policy==c.ID[0]
    ticks = sorted(c.SYMBOLS)
    pos = pd.DataFrame(dict(ticker=ticks,bar=0,vremya=DATE,den=DATE,open=1.,high=1.,low=1.,close=1.,
                            volume=0.,div=0.,zapret_div=False,i_setki=0,i_dnya=0,position=0.))
    if side and not ctrl:
        pos = pos.assign(decision_time=DATE+pd.Timedelta(minutes=10),typical=1.,vplus=0.,minute=0)
    dni = pd.DataFrame(dict(ticker=ticks,den=DATE,net=0.,eksp=0.,vhody=0,oborot=0.,komissiya=0.))
    rate = pd.DataFrame(dict(date=[DATE],rate=[.1]))
    cal = rate[['date']].copy()
    tables = {k:blank(v) for k,v in c.MONEY.items()}
    for k in list(tables):
        if k.startswith('c105_'):
            tables[k] = rate.rename(columns=dict(rate='nominal_rate'))
    tables.update(positions=pos,dni=dni,best5_reduced_days=dni.copy(),rate=rate,source_calendar=cal)
    inv = {t:dict(rows=1,time_sha256='0'*64) for t in ticks}
    meta = dict(input_arrays=dict(annual_rate_schema=dict(index_name=None),frames=inv),
                rate_view_id='test',rate_view_proof={},rate_evidence_schema={})
    if ctrl:
        tables['ledger'] = pd.DataFrame(dict(ticker=ticks,bar=0,timestamp=DATE,old_x=1.,x=0.,
                                             delta_x=-1.,fee=.0005,reason=c.CTRL_REASON[side]))
        tables['aux_table'] = pd.DataFrame({'a':[2**62+1],'b':[.1]})
        tables['events'] = pd.DataFrame(columns=['ticker','signal_time'] if side else ['unavailable_public_E_API'])
        meta.update(potential_events='unavailable_public_E_API',public_aux={'x':[2,True]},
                    inherited_auxiliary_from=[None,c.CTRL[0],None,c.CTRL[2]][index],
                    best5_trade_convention='E_public_child_trades_reference' if not index else 'nonzero_position_series')
        if side:
            meta.update(book='own independent day/trade/W5/reducers',transition_journal='executed changes only',
                        internal_rank='public auxiliary only')
            tables['source_calendar'] = cal.assign(cal=1,annual_rate=.1)
        else:
            right = {t:dict(timestamp=str(DATE),close=1.,position=0.) for t in ticks}
            meta.update(frame_summary=dict(sum_net=0.,sum_fees=0.,sum_exposure=0.,n_dates=1,right_mark=right,
                                           rate_index_type='DatetimeIndex',rate_index_name=None),
                        transition_journal='executed position changes, not potential events',
                        internal_rank='unavailable_public_E_API unless among saved public auxiliary tables',
                        input_bar_inventory=inv)
    else:
        tables.update({name:blank(spec) for name,spec in c.TRACE.items()})
        for name in set(c.TRACE)-{'source_native','source_common'}:
            for field in tables[name]:
                dtype = ('datetime64[ns]' if field in 'day signal_start signal_time signal_date decision_time timestamp cap at d1 d2 d3 d4'.split()
                         else 'int64' if field in 'bar direction end_bar open_bar m_mask b_mask'.split()
                         else 'bool' if field in 'ready volume_ok qualified admitted admission_ready selected discount anchor g free occupied sold spent active'.split()
                         else 'float64' if field in 'level typical weight Q0 L_star old_x x delta_x fee price'.split() else 'object')
                tables[name][field] = tables[name][field].astype(dtype)
        meta.update(input_bar_inventory=inv,policy_id=policy,offset=0,policy_years=list(range(2015,2022)),
                    source_digest='2'*64,feature_version='C131:T-S6:1')
    scores = dict.fromkeys(c.SCORES,0.)
    scores.update(years={str(y):0. for y in range(2015,2022)},
                  deviations=dict(sharpe_ew=1.,dohodnost_pct=1.,prosadka_pct=0.,dolya_pribylnyh_dnej_pct=1.))
    if policy==T:
        scores['primary_screen'] = dict(sharpe=False,years=False,measure=True,drawdown=True,without_best5=False)
    return dict(tables=tables,metadata=meta,metrics=scores)


@pytest.fixture(scope='module')
def books():
    return [{p:{name:make_view(p,s,k) for k,name in enumerate(c.CTRL if p==c.ID[0] else ['primary'])}
             for p in c.ID} for s in (0,1)]


def test_scopes(books):
    left,right = books
    result = c.compare_views(left,right)
    assert (result['callbacks'],result['views'],result['position_arrays'])==(8,11,187)
    assert result['status']=='PASS' and result['max_abs']==0.
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('name',c.CTRL)
@pytest.mark.parametrize('key,col,value',[
    ('source_calendar','annual_rate',.11),('source_calendar','cal',2),('aux_table','a',2**62+2),
    ('aux_table','b',.1+1e-14),('ledger','reason','unknown'),('ledger','fee',.0006),
    ('best5_reduced_days','net',1e-14),('rate','rate',.2),('positions','position',1e-15),
    ('c105_rate_adjusted_nominal','nominal_rate',.13)])
def test_control(books,name,key,col,value):
    left,right = deepcopy(books)
    right[c.ID[0]][name]['tables'][key].loc[0,col] = value
    with pytest.raises(ValueError,match=name):
        c.compare_views(left,right)


@pytest.mark.parametrize('field,value',[('minute',1),('vplus',.1),('typical',1.001),
                                         ('decision_time',DATE),('close',1.+1e-14)])
def test_derived(books,field,value):
    left,right = deepcopy(books)
    right[c.ID[1]]['primary']['tables']['positions'].loc[0,field] = value
    with pytest.raises(ValueError,match='positions'):
        c.compare_views(left,right)


@pytest.mark.parametrize('bad',['id','policy','view','metadata','screen','aux','duplicate','column','schema',
                                'order','role','legacy','status','ledger','rate','censored','trade','deduction'])
def test_invalid_views(books,bad):
    left,right = deepcopy(books)
    ctrl = right[c.ID[0]][c.CTRL[0]]
    ref = right[c.ID[1]]['primary']
    tables = ref['tables']
    if bad=='id':
        del right[T]
    elif bad=='policy':
        ref['metadata']['policy_id'] = 'C130'
    elif bad=='view':
        del right[c.ID[0]][c.CTRL[2]]
    elif bad=='metadata':
        ref['metadata']['input_arrays']['frames']['AFLT']['rows'] = 2
    elif bad=='screen':
        right[T]['primary']['metrics']['primary_screen']['measure'] = False
    elif bad=='aux':
        ctrl['metadata']['public_aux']['x'][1] = 1
    elif bad=='duplicate':
        tables['positions'].loc[1,'ticker'] = 'AFLT'
    elif bad=='column':
        tables['dni'] = tables['dni'].drop(columns='vhody')
    elif bad=='schema':
        tables['events'] = tables['events'][list(reversed(tables['events'].columns))]
    elif bad=='order':
        tables['dni'] = tables['dni'].iloc[::-1].reset_index(drop=True)
    elif bad=='role':
        ctrl['metadata']['book'] = 'author'
    elif bad=='legacy':
        ctrl['tables']['events'] = pd.DataFrame(columns=['unavailable_public_E_API'])
    elif bad=='status':
        tables['edges'].loc[0] = ['AFLT','s','filled','filled','none']
    elif bad=='ledger':
        tables['ledger'].loc[0] = ['AFLT',0,DATE,0.,1.,1.,.0005,1.,'s','entry',DATE]
    elif bad=='rate':
        tables['c105_rate_base_calendar'].loc[0,'date'] = DATE+pd.Timedelta(days=1)
    else:
        row = dict(trade_id=1,ticker='AFLT',vhod=DATE,vyhod=pd.NaT,storona='long',ves=1.,cena_vhoda=1.,
                   cena_vyhoda=np.nan,barov=1,rezultat=.1,prichina='otkryta',rank=1,removed=True,deduction_day=DATE)
        for obj in [left,right]:
            obj[c.ID[1]]['primary']['tables']['best5_selected'] = pd.DataFrame([row])
        col,v = dict(censored=('vyhod',DATE),trade=('trade_id',2),deduction=('deduction_day',DATE+pd.Timedelta(days=1)))[bad]
        tables['best5_selected'].loc[0,col] = v
    with pytest.raises(ValueError):
        c.compare_views(left,right)


def test_tolerance(books):
    left,right = deepcopy(books)
    for obj,v in [(left,1.e-13),(right,2.e-13)]:
        obj[c.ID[1]]['primary']['tables']['dni'].loc[0,'net'] = v
    assert c.compare_views(left,right)['max_abs']==1.e-13
    for v in [-1.e-13,0.,1.e-7,np.nan,np.inf]:
        right[c.ID[1]]['primary']['tables']['dni'].loc[0,'net'] = v
        with pytest.raises(ValueError,match='AFLT'):
            c.compare_views(left,right)


@pytest.fixture(scope='module')
def analysis():
    fixed = c.fixed_rows()
    tables = {}
    for name,spec in c.ANALYSIS.items():
        keys,cols = c.schema(spec)
        frame = pd.DataFrame(sorted(fixed.get(name,[])),columns=keys)
        for col in cols:
            if col not in keys:
                z = 0. if col in c.FLOAT or col=='bound' else False if col in c.FLAGS else 0 if col in c.NUM else None
                frame[col] = z
            if col in c.DATETIME:
                frame[col] = pd.to_datetime(frame[col])
            elif col in ('removed_t','removed_p','both'):
                frame[col] = frame[col].astype('boolean')
            elif col in ('held','wait_signal','wait_open','delay'):
                frame[col] = frame[col].astype('Int64')
            elif col not in c.NUM|c.FLOAT|c.FLAGS|{'bound'}:
                frame[col] = frame[col].astype('string')
        tables[name] = frame
    gate = tables['gate']
    for j,row in enumerate(gate.itertuples()):
        op,bound = c.gate_rule(row.id,row.test)
        rhs = {'dates':20,'tickers':5}.get(row.test.split('_')[0],0.)
        if ':TARGET:' in row.id:
            rhs = {'sharpe':2.06,'days':61.4,'dd':-4.7,'return':3.7}[row.test]
        diff = 1. if op=='GT' else 0.
        gate.loc[j,['lhs','rhs','diff','oriented_diff','op','bound','status','reason']] = (
            rhs+diff,rhs,diff,diff,op,bound,'PASS','met')
    return dict(schema='C131.analysis.v1',status='PASS',tables=tables)


def test_analysis(analysis):
    result = c.compare_analysis(analysis,deepcopy(analysis))
    assert result['tables']==15 and result['gates']==87
    assert result['max_abs']==0. and json.loads(json.dumps(result))==result


@pytest.mark.parametrize('key',list(c.ANALYSIS))
def test_every_table(analysis,key):
    right = deepcopy(analysis)
    right['tables'][key]['other'] = True
    with pytest.raises(ValueError,match=key):
        c.compare_analysis(analysis,right)


@pytest.mark.parametrize('case',['status','sign','na','dup','order','wrong_key','missing','clock','type','null','schema'])
def test_analysis_cases(analysis,case):
    right = deepcopy(analysis)
    data = right['tables']
    if case=='status':
        data['gate'].loc[0,'status'] = 'INCONCLUSIVE'
    elif case=='sign':
        data['amount'].loc[0,'x'] = -1.e-16
    elif case=='na':
        data['delta'].loc[0,'common'] = np.nan
    elif case=='dup':
        data['risk'] = pd.concat([data['risk'].iloc[:1],data['risk']],ignore_index=True)
    elif case=='order':
        data['cell'] = data['cell'].iloc[::-1].reset_index(drop=True)
    elif case=='wrong_key':
        data['gate'].loc[0,'id'] = 'C100'
    elif case=='missing':
        data['cell'] = data['cell'].iloc[1:].reset_index(drop=True)
    elif case=='clock':
        data['risk'].loc[0,'peak'] = DATE+pd.Timedelta(hours=1)
    elif case=='type':
        data['hours']['hour'] = data['hours'].hour.astype(float)
    elif case=='null':
        data['gate'].loc[0,'test'] = None
    else:
        right['schema'] = 'C130'
    with pytest.raises(ValueError):
        c.compare_analysis(analysis,right)


def test_not_passing_does_not_invalidate_comparison(analysis):
    obj = deepcopy(analysis)
    gate = obj['tables']['gate']
    test = gate['test'].eq('mean')
    gate.loc[test,['lhs','diff','oriented_diff']] = np.nan
    gate.loc[test,['reason','status']] = ['under_support','INCONCLUSIVE']
    obj['status'] = 'INCONCLUSIVE'
    result = c.compare_analysis(obj,deepcopy(obj))
    assert result['status']=='PASS' and result['analysis_status']=='INCONCLUSIVE'
    obj['status'] = 'PASS'
    with pytest.raises(ValueError,match='analysis/status'):
        c.compare_analysis(obj,deepcopy(obj))


@pytest.mark.parametrize('bad',['bound','op','oriented_diff','unsupported','target'])
def test_joint_invalid_gate(analysis,bad):
    obj = deepcopy(analysis)
    gate = obj['tables']['gate']
    if bad=='target':
        sel = gate['id'].eq('C131:TARGET:T-S6')&gate['test'].eq('days')
        gate.loc[sel,['lhs','rhs']] = [51.,51.]
    elif bad=='unsupported':
        gate.loc[0,'reason'] = 'under_support'
    else:
        gate.loc[0,bad] = dict(op='LE',bound=1e-14,oriented_diff=-1.)[bad]
    with pytest.raises(ValueError,match='C131:'):
        c.compare_analysis(obj,deepcopy(obj))


def test_nullable_flow(analysis):
    obj = deepcopy(analysis)
    empty = obj['tables']['flow']
    sample = pd.DataFrame([dict(p='T',i='AFLT',at=DATE,source='a',route='DAY',g=False,free=True,
                                occupied=False,sold=False,spent=False,active=False,prev_sell=pd.NaT,
                                first='filter',own='none',legacy='none',entry=pd.NaT,exit=pd.NaT,cap=pd.NaT,
                                end='none',wait_signal=None,wait_open=None,gap=np.nan,delay=None,held=None)])
    obj['tables']['flow'] = sample.astype(empty.dtypes.to_dict())
    other = deepcopy(obj)
    assert c.compare_analysis(obj,other)['status']=='PASS'
    other['tables']['flow'].loc[0,'held'] = 0
    with pytest.raises(ValueError,match='flow/held'):
        c.compare_analysis(obj,other)


def test_dual_mutation_trace_order(books):
    left,right = deepcopy(books)
    for book in [left,right]:
        flags = book[c.ID[1]]['primary']['tables']['flags']
        flags.loc[0] = ['AFLT','s','NIGHT',True,True,False,False,False,False]
    with pytest.raises(ValueError,match='flags/order'):
        c.compare_views(left,right)


def test_nonempty_orders_status(books):
    left,right = deepcopy(books)
    for book in [left,right]:
        tables = book[c.ID[1]]['primary']['tables']
        tables['orders'].loc[0] = ['AFLT','s',0,'div',1]
        tables['edges'].loc[0] = ['AFLT','s','div','div','none']
    right[c.ID[1]]['primary']['tables']['edges'].loc[0,'legacy_status'] = 'expired'
    with pytest.raises(ValueError,match='edges/legacy_status'):
        c.compare_views(left,right)


def test_public_elapsed(books):
    left,right = deepcopy(books)
    for book,value in [(left,0.),(right,7.25)]:
        for v in c.CTRL:
            book[c.ID[0]][v]['metadata']['public_aux']['aux_sekund'] = value
    result = c.compare_views(left,right)
    assert result['aux_sekund']=={c.ID[0]+'/'+v:dict(author=0.,independent=7.25) for v in c.CTRL}
    assert result['max_abs']==0.
    assert right[c.ID[0]][c.CTRL[0]]['metadata']['public_aux']['aux_sekund']==7.25
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('bad',[False,1,'0',-1.,np.inf,-np.inf,np.nan,None,'missing','extra'])
def test_public_elapsed_invalid(books,bad):
    left,right = deepcopy(books)
    if bad!='extra':
        left[c.ID[0]][c.CTRL[0]]['metadata']['public_aux']['aux_sekund'] = 1.
    if bad!='missing':
        right[c.ID[0]][c.CTRL[0]]['metadata']['public_aux']['aux_sekund'] = 1. if bad=='extra' else bad
    with pytest.raises(ValueError,match='public_aux/aux_sekund'):
        c.compare_views(left,right)


@pytest.mark.parametrize('key',['aux_other_seconds','nested','aux_sekund_more'])
def test_elapsed_scope(books,key):
    left,right = deepcopy(books)
    for book,value in [(left,0.),(right,1.e-15)]:
        aux = book[c.ID[0]][c.CTRL[0]]['metadata']['public_aux']
        aux['aux_sekund'] = value
        aux[key] = {'aux_sekund':value} if key=='nested' else value
    with pytest.raises(ValueError,match='public_aux/'+key):
        c.compare_views(left,right)


def enriched(book,view):
    tables = book[c.ID[0]][view]['tables']
    frame = tables['positions']
    tables['positions'] = frame.assign(**{k:float(n) for n,k in enumerate(c.ENRICHED)})
    return tables['positions']


def test_enriched_standard(books):
    left,right = deepcopy(books)
    assert len(set(c.ENRICHED))==17
    for view in c.CTRL[:3]:
        for book in (left,right):
            enriched(book,view).loc[0,'atr'] = np.nan
    assert c.compare_views(left,right)['max_abs']==0.


@pytest.mark.parametrize('bad',['author','independent','both_missing_one','fullraw','primary','nan','dtype'])
def test_bad_enriched(books,bad):
    left,right = deepcopy(books)
    for book,role in [(left,'author'),(right,'independent')]:
        if bad=='primary':
            t = book[c.ID[1]]['primary']['tables']
            t['positions'] = t['positions'].assign(**dict.fromkeys(c.ENRICHED,0.))
        elif bad!=role:
            f = enriched(book,c.CTRL[-1] if bad=='fullraw' else c.CTRL[0])
            if bad=='both_missing_one':
                del f['S2']
            if bad=='nan' and role=='author':
                f.loc[0,'tr_bum_50'] = np.nan
            if bad=='dtype' and role=='independent':
                f['P'] = f.P.astype('float32')
    with pytest.raises(ValueError,match='positions'):
        c.compare_views(left,right)


@pytest.mark.parametrize('field',c.ENRICHED)
def test_enriched_exact(books,field):
    left,right = deepcopy(books)
    view = c.CTRL[c.ENRICHED.index(field)%3]
    enriched(left,view)
    frame = enriched(right,view)
    frame.loc[0,field] += 1.e-14
    with pytest.raises(ValueError,match='positions/'+field):
        c.compare_views(left,right)
