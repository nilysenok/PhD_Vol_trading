"""Small independent C131 generated examples, no file inputs or public E."""
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c131_independent_pipeline as p
from c131_independent_day import permit,complete,generate,HOUR,STEP
from c131_independent_queue import execute
from c114_independent_source import EVENT,contexts

T,DAY,REF = 'C131:T-S6','C131:DAY-S6','C131:REF118-S6'
A,B = p.TICKERS[:2]
D = pd.Timestamp('2015-01-09')
Y = pd.bdate_range(end=D-pd.Timedelta(days=1),periods=22)


def row(ts,c=100.,o=100.,v=10.,div=False):
    return ts,o,max(c,o)+1.,min(c,o)-1.,c,v,0.,div


def frame(rows):
    return pd.DataFrame(rows,columns=p.SOURCE_FIELDS)


def history():
    data = [row(d+10*HOUR) for d in Y[:-4]]
    for d in Y[-4:]:
        for h in range(10,18):
            for j in range(6):
                data.append(row(d+h*HOUR+j*STEP,100.5 if j==5 and h in (11,16) else 100.))
    return data


def tape():
    return frame(history()+[row(D+10*HOUR),row(D+11*HOUR-STEP,75.),
                            row(D+11*HOUR,150.,v=10000.),row(D+12*HOUR-STEP,70.),
                            row(D+12*HOUR,120.),row(D+17*HOUR+4*STEP),
                            row(D+18*HOUR+2*STEP),row(D+pd.Timedelta(days=3,minutes=610))])


def market(a=None):
    raw = {t:frame([row(D+10*HOUR)]) for t in p.TICKERS}
    raw[A] = tape() if a is None else a
    dates = pd.DatetimeIndex(sorted(set(raw[A].vremya.dt.normalize())|{D}))
    r = pd.Series(.01,index=dates)
    rates = {f'rate_{v}_{k}':r.copy() for v in ['base','adjusted'] for k in ['calendar','nominal']}
    return p.prepare_market_boundary(dict(bary=raw,dni=dates,stavka=r,c105_rate_evidence=rates,
                                    c105_rate_view='generated',c105_rate_proof={}))


def test_callbacks():
    jobs = p.callbacks(None,None,None,None)
    assert tuple(jobs)==p.ALL_IDS
    with pytest.raises(ValueError):
        p.score_result({},'S5')


@pytest.mark.parametrize('name,kw',[(REF,{'offset':True}),(DAY,{'offset':1}),(T,{'years':[2015,2015]}),
                                   (T,{'years':[2015.]}),('C131:CTRL-S6',{}),('C131:T-S5',{})])
def test_bad_id(name,kw):
    with pytest.raises(ValueError) as r:
        p.central_result(market(),name,**kw)
    assert r.value.c131_partial=={}


@pytest.mark.parametrize('field',['den','i_dnya','i_setki','vremya','div','zapret_div'])
def test_bad_boundary(field):
    m = market()
    b = m['bary'][A]
    if field=='div':
        b.loc[0,field] = float('inf')
    elif field=='zapret_div':
        b[field] = 3
    else:
        b.loc[0,field] = b.loc[1,field]
    with pytest.raises(ValueError):
        p.central_result(m,T)


def test_integrated():
    m = market()
    cache = p.SourceCache()
    def tables(name):
        v = p.central_result(m,name,cache=cache)['views']['primary']
        assert v['metadata']['feature_version']=='C131:T-S6:1'
        assert v['metadata']['policy_years']==[2015]
        return v['tables']
    t = tables(T)
    h = t['day_hours']
    h = h[(h.ticker==A)&(h['at'].dt.normalize()==D)]
    assert len(h)==1 and h.iloc[0]['at']==D+11*HOUR and h.iloc[0].anchor
    assert h.iloc[0].m_mask==255 and h.iloc[0].b_mask==210
    assert t['flags'].route.tolist()==['DAY','NIGHT']
    assert t['decisions'].reason.tolist()==['selected','occupied_or_closed_day']
    assert t['ledger'].timestamp.tolist()==[D+11*HOUR,D+12*HOUR]
    assert t['trades'].shape[0]==1 and t['best5_selected'].shape[0]==1
    assert t['dni'].komissiya.sum()==pytest.approx(.001)
    assert t['trades'].rezultat.iloc[0]==pytest.approx(t['dni'].net.sum())
    assert len(t['source_native']) and len(t['source_common'])
    left = tables('C131:LEFT-S6')
    assert left['decisions'].reason.tolist()==['filter','selected']
    ref = tables(REF)
    assert ref['day_hours'].empty and ref['orders'].status.tolist()==['filled']
    pd.testing.assert_frame_equal(left['ledger'],ref['ledger'])
    day = tables(DAY)
    assert day['crossings'].empty and day['evening'].empty
    pd.testing.assert_frame_equal(day['ledger'],t['ledger'])
    m['bary'][A].loc[0,'close'] = 100.2
    with pytest.raises(ValueError,match='Changed'):
        tables(T)


def source(raw):
    return generate(contexts({A:raw},None),D,D+16*HOUR)


def test_late_hour_and_equalities():
    b = frame(history()+[row(D+10*HOUR),row(D+16*HOUR-STEP,70.)])
    hours,e = source(b)
    assert len(hours)==6 and e.signal_time.tolist()==[D+16*HOUR]
    assert hours.reason.tolist()==['missing']*5+['ready']
    assert hours.iloc[-1].d1==Y[-1] and hours.iloc[-1].d4==Y[-4]
    assert complete(b)[Y[-1],10]==0
    assert complete(b)[Y[-1],11]==1
    b.loc[len(b)-1,'volume'] = 0.
    h,e = source(b)
    assert e.empty and h.reason.iat[-1]=='zero'


@pytest.mark.parametrize('kind',['zero','shift','gap'])
def test_window(kind):
    b = tape()
    m = (b.vremya>=Y[-1]+10*HOUR)&(b.vremya<Y[-1]+11*HOUR)
    if kind=='shift':
        # Move only the first hour into the empty interval before 10.
        b.loc[m,'vremya'] -= pd.Timedelta(minutes=1)
    elif kind=='zero':
        b.loc[m,'volume'] = 0.
    else:
        b = b.drop(b.index[m][:1])
    h,e = source(b)
    assert h.m_mask.iloc[0]==254 and h.discount.iloc[0]
    assert e.signal_time.tolist()==[D+12*HOUR]


@pytest.mark.parametrize('name,mask',[('T',18),('DAY',18),('LEFT',9),('RIGHT',36),('OLD',192)])
def test_filters(name,mask):
    assert permit(f'C131:{name}-S6',mask)
    assert not permit(f'C131:{name}-S6',255-mask)
    assert permit('C131:BASE-S6',0)


def queue(raw,signals,name=T,horizon=None):
    cache = p.SourceCache()
    cache.raw = {A:raw}
    rows = []
    signs = []
    for j,(at,night,mask) in enumerate(signals):
        rows.append((A,str(j),'S6',j,at-STEP,at,at.normalize(),True,1.,1.,'ready' if night else 'day'))
        if not night:
            signs.append((A,at,mask,True))
    source = dict(events=pd.DataFrame(rows,columns=EVENT),
                  day_hours=pd.DataFrame(signs,columns=['ticker','at','b_mask','anchor']))
    return execute(cache,source,name,horizon if horizon is not None else raw.vremya.max()+STEP)


AT,NIGHT = D+11*HOUR,D+17*HOUR+5*STEP
SIGNALS = [(AT,False,255),(NIGHT,True,0)]


@pytest.mark.parametrize('kind',['div','expired','filled'])
def test_day_blocks_evening(kind):
    first = AT+STEP if kind=='expired' else AT+pd.Timedelta(minutes=5)
    b = frame([row(AT-STEP),row(first,110.,140.,0.,kind=='div'),row(AT+HOUR),
               row(NIGHT-STEP),row(NIGHT+3*STEP)])
    pos,z = queue(b,SIGNALS)
    assert z['orders'].status.tolist()==[kind]
    assert z['flags'].spent.tolist()==[False,True]
    assert z['decisions'].reason.iloc[1]==('occupied_or_closed_day' if kind=='filled' else 'spent')
    if kind=='filled':
        assert pos[A].tolist()==[0.,1.,0.,0.,0.]
        assert z['ledger'].timestamp.tolist()==[first,AT+HOUR]
    else:
        assert not pos[A].any() and z['ledger'].empty


def test_weekend_open():
    saturday = D+pd.Timedelta(days=1,hours=9)
    b = frame([row(AT-STEP),row(AT),row(saturday,v=0.)])
    x,z = queue(b,SIGNALS[:1])
    assert z['ledger'].timestamp.tolist()==[AT,saturday]
    assert x[A].tolist()==[0.,1.,0.]


def test_coincident_sale():
    mon = AT+pd.Timedelta(days=3)
    b = frame([row(NIGHT-STEP),row(NIGHT+3*STEP),row(mon-STEP),row(mon),row(mon+STEP)])
    # Monday 10:50 bar satisfies the overdue sale before 11:00.
    _,z = queue(b,[SIGNALS[1],(mon,False,255)])
    assert z['flags'].sold.tolist()==[False,True]
    _,z = queue(b.drop(2).reset_index(drop=True),[SIGNALS[1],(mon,False,255)])
    assert z['flags'].occupied.tolist()==[False,True]
    assert z['ledger'].timestamp.iloc[-1]==mon and len(z['orders'])==1


@pytest.mark.parametrize('name,status',[(REF,'expired'),(T,'pending')])
def test_edge(name,status):
    b = frame([row(NIGHT-STEP)])
    x,z = queue(b,SIGNALS[1:],name,D+19*HOUR)
    assert z['orders'].status.tolist()==[status]
    assert z['edges'].values.tolist()==[[A,'0','pending','expired','none']]
    assert not x[A].any()


@pytest.mark.parametrize('suffix,expected',[([], 'mark'),([row(AT+5*STEP)],'pending')])
def test_mark(suffix,expected):
    x,z = queue(frame([row(AT-STEP),row(AT)]+suffix),SIGNALS[:1])
    assert z['edges'].exit_status.tolist()==[expected]
    assert z['ledger'].fee.sum()==.0005 and x[A][-1]==1.


@pytest.mark.parametrize('phase',[0,1])
def test_damage(phase):
    b = tape()
    key = 'open' if phase else 'close'
    b.loc[b.vremya==(AT if phase else AT-STEP),key] = -1.
    with pytest.raises(ValueError,match='DOMAIN_ERROR') as error:
        p.central_result(market(b),T)
    ex = error.value
    assert ex.c131_damage[:3]==(AT,phase,A)
    z = ex.c131_partial
    assert len(z)==9 and z['ledger'].empty and len(z['events'])==phase
    assert z['orders'].status.tolist()==['pending']*phase
    assert (z['day_hours']['at']<=AT if phase else z['day_hours']['at']<AT).all()


def test_causality():
    b = tape()
    h,e = source(b)
    b.loc[b.vremya>=AT,['open','high','close']] = 9999.
    b.loc[b.vremya>=AT,'volume'] = 0.
    x,y = source(b)
    pd.testing.assert_frame_equal(h,x)
    pd.testing.assert_frame_equal(e,y)
    c = contexts({B:b,A:b},None)
    r = generate(c,D,D+16*HOUR)
    other = generate(dict(reversed(list(c.items()))),D,D+16*HOUR)
    for left,right in zip(r,other):
        pd.testing.assert_frame_equal(left,right)


def test_halfopen_and_warmup():
    earlier = pd.Timestamp('2014-12-30 11:00')
    b = frame([row(earlier-STEP),row(earlier),row(AT-STEP),row(AT+STEP)])
    _,z = queue(b,[(earlier,False,255),SIGNALS[0]])
    assert z['decisions'].reason.tolist()==['warmup','selected']
    assert z['orders'].status.tolist()==['expired']


@pytest.mark.parametrize('phase,status',[(0,'pending'),(1,'expired')])
def test_damage_on_expiry(phase,status):
    b = tape()
    b = b.loc[b.vremya!=AT].reset_index(drop=True)
    # Error in another ticker. A has no open in the order window.
    m = market(b)
    value = AT+STEP if phase else AT
    other = frame([row(value)])
    other.loc[0,'open' if phase else 'low'] = 0.
    m['bary'][B] = other
    m.pop('setka')
    m = p.prepare_market_boundary(m)
    with pytest.raises(ValueError,match='DOMAIN_ERROR') as error:
        p.central_result(m,T)
    z = error.value.c131_partial
    assert error.value.c131_damage[:3]==(AT+STEP,phase,B)
    assert z['orders'].status.tolist()==[status]
    assert z['ledger'].empty and z['edges'].legacy_status.tolist()==[status]


def test_empty_typed_and_money():
    m = market(frame([row(D+10*HOUR)]))
    result = p.central_result(m,DAY)
    t = result['views']['primary']['tables']
    assert t['orders'].empty and t['ledger'].empty and t['flags'].empty
    assert str(t['orders'].open_bar.dtype)=='int64' and str(t['flags'].free.dtype)=='bool'
    assert str(t['ledger'].timestamp.dtype)=='datetime64[ns]'
    assert t['trades'].empty and t['best5_selected'].empty and t['dni'].net.eq(0.).all()
    scores = p.score_result(result,'S6')['primary']
    assert scores['prosadka_pct']==scores['removed_best5']==0


def test_censored_money():
    m = market(tape().loc[lambda b:b.vremya<=AT].copy())
    book = p.central_result(m,T)['views']['primary']['tables']
    assert book['edges'].exit_status.tolist()==['mark']
    assert book['trades'].vyhod.isna().all()
    assert book['dni'].komissiya.sum()==.0005
    assert book['best5_selected'].deduction_day.tolist()==[D]


def test_boundary_trade_and_w5():
    d = pd.Timestamp('2018-12-31')
    night = d+17*HOUR+5*STEP
    due = pd.Timestamp('2019-01-01 10:10')
    ends = pd.Timestamp('2019-01-02 11:00')
    b = frame([row(night-STEP),row(night+3*STEP),row(due,o=101.),row(ends-STEP),
               row(ends),row(ends+HOUR,o=110.)])
    m = market(b)
    def money(signals):
        x,z = queue(b,signals)
        positions = {t:x[A] if t==A else [0.] for t in p.TICKERS}
        return p.assemble(m,positions)
    first = [(night,True,0)]
    alone = money(first)
    both = money(first+[(ends,False,255)])
    assert alone['trades'].vyhod.tolist()==[due]
    assert alone['best5_selected'].deduction_day.tolist()==[due.normalize()]
    assert both['best5_selected'].vhod.tolist()==[ends]
    assert both['best5_ranking']['rank'].tolist()==[1,2]
    pd.testing.assert_series_equal(alone['trades'].iloc[0],both['trades'].iloc[0])


def test_threshold_and_zero_indicator():
    b = tape()
    ctx = contexts({A:b},None)
    std = ctx[A]['standard']
    i = std.index[std.decision_time==AT][0]
    std.loc[i,'Wstd'] = 100.
    std.loc[i,'A14'] = 5.
    std.loc[i,'close'] = 97.
    h,_ = generate(ctx,D,AT)
    assert h.anchor.iat[-1]
    std.loc[i,'A20'] = 0.
    h,_ = generate(ctx,D,AT)
    assert h.reason.iat[-1]=='nonpositive'
    std.loc[i,'A20'] = float('inf')
    with pytest.raises(ValueError):
        generate(ctx,D,AT)


def test_calendar_not_repaired():
    m = market()
    m.pop('setka')
    m['dni'] = m['dni'][1:]
    with pytest.raises(ValueError,match='Union dates'):
        p.central_result(m,T)


def test_missing_rate_proof():
    m = market()
    m['c105_rate_evidence'].pop('rate_adjusted_nominal')
    with pytest.raises(ValueError,match='Missing rates'):
        p.central_result(m,T)


def test_overlapping_bars():
    b = tape()
    b.loc[b.vremya==AT,'vremya'] = AT-pd.Timedelta(seconds=1)
    with pytest.raises(ValueError,match='Time order'):
        p.central_result(market(b),DAY)


def test_earliest_damage():
    b = tape()
    b.loc[0,'open'] = float('nan')
    with pytest.raises(ValueError,match='DOMAIN_ERROR') as error:
        p.central_result(market(b),T)
    assert len(error.value.c131_partial)==9
    assert all(v.empty for v in error.value.c131_partial.values())
