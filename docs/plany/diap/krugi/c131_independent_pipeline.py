"""Independent time-window projection. Caller supplies bounded in-memory frames only."""
import numpy as np
import pandas as pd
from c102_provenance import digest
from c106_book import input_inventory
from c107_book import prepare_market_boundary
from c107_independent_book import assemble,score_result as reduce_scores
from c109_independent_rates import attach
from c109_independent_controls import control_result
from c109_inputs import input_proof
from c112_independent_book import SOURCE_FIELDS,context_tables
from c114_independent_source import TICKERS,EVENT,normalize,contexts,require
from c118_independent_source import crossings,evening,CROSSINGS,EVENING
from c131_independent_day import HOURS,generate,STEP
from c131_independent_queue import execute

ALL_IDS = ('C131:CTRL-S6','C131:REF118-S6','C131:BASE-S6','C131:LEFT-S6',
           'C131:RIGHT-S6','C131:OLD-S6','C131:DAY-S6','C131:T-S6')
CENTRES = ALL_IDS[-1:]
CONTROL_IDS = ALL_IDS[:1]
DIAGNOSTICS = ALL_IDS[1:-1]
NATIVE = ('ticker bar vremya den decision_time R3 A14 Vbar20 previous_day_close Wstd '
          'zone previous_zone cross_S5 cross_S6 source_ready').split()
COMMON = 'ticker den A20 Q0 A20_defined Q0_defined'.split()
DTYPES = {}
for dtype,fields in [
    ('datetime64[ns]','day signal_start signal_time signal_date decision_time timestamp cap at d1 d2 d3 d4'),
    ('int64','bar direction end_bar open_bar m_mask b_mask'),
    ('bool','ready volume_ok qualified admitted admission_ready selected discount anchor g free occupied sold spent active'),
    ('float64','level typical weight Q0 L_star old_x x delta_x fee price')]:
    DTYPES.update(dict.fromkeys(fields.split(),dtype))


def trace(tables):
    out = {}
    for k,b in tables.items():
        by = (['ticker','day'] if k=='evening' else ['ticker','at'] if k=='day_hours'
              else ['ticker','bar','direction'] if k=='crossings' else ['ticker','bar'])
        typed = b.astype({c:DTYPES.get(c,'object') for c in b})
        if k not in ('edges','flags'):
            require(not typed.duplicated(by).any(),'Duplicate trace '+k)
            typed = typed.sort_values(by,kind='stable')
        out[k] = typed.reset_index(drop=True)
    return out


def boundary(market,years):
    require('dni' in market and set(market['bary'])==set(TICKERS),'Missing calendar or wrong basket')
    for b in market['bary'].values():
        require(len(b)>0 and b.columns.is_unique and set(SOURCE_FIELDS)<=set(b),'Bad raw schema')
    m = prepare_market_boundary(market)
    require(sorted(m['bumagi'])==list(TICKERS),'Bad money basket')
    dates = pd.DatetimeIndex(m['dni'])
    grid = pd.DatetimeIndex(m['setka'])
    require(grid.tz is None and grid.is_unique and grid.is_monotonic_increasing and
            grid[0]>=pd.Timestamp('2014-01-01') and grid[-1]<pd.Timestamp('2021-12-31'),'Grid')
    require(dates.equals(grid.normalize().unique()) and dates.equals(pd.DatetimeIndex(market['dni'])),'Union dates')
    if 'setka' in market:
        require(grid.equals(pd.DatetimeIndex(market['setka'])),'Supplied grid')
    for ticker,raw in market['bary'].items():
        for key in ('den','i_setki','i_dnya'):
            if key in raw:
                require(np.array_equal(raw[key],m['bary'][ticker][key]),'Supplied index')
    seen = np.zeros(len(grid),bool)
    for b in m['bary'].values():
        ts = pd.DatetimeIndex(b.vremya)
        require(not ts.hasnans and ts.tz is None and ts.is_monotonic_increasing and
                (np.diff(ts.as_unit('ns').asi8)>=STEP.value).all(),'Time order')
        idx = grid.get_indexer(ts)
        require((idx>=0).all() and b.i_setki.dtype.kind in 'iu' and b.i_dnya.dtype.kind in 'iu'
                and np.array_equal(idx,b.i_setki) and pd.DatetimeIndex(b.den).equals(ts.normalize())
                and np.array_equal(dates.get_indexer(ts.normalize()),b.i_dnya),'Index mismatch')
        seen[idx] = True
        require(np.isfinite(b['div'].to_numpy(float)).all() and b.zapret_div.isin([True,False]).all(),'Dividend')
    require(seen.all(),'Grid union')
    chosen = sorted({d.year for d in dates if d.year>=2015})
    if years is not None:
        given = list(years)
        require(all(type(y) is int for y in given) and given==chosen,'Years mismatch')
    require(chosen and np.isfinite(m['stavka'].reindex(dates).to_numpy(float)).all(),'Calendar or rate')
    return m,chosen


class SourceCache:
    def __init__(self):
        self.key = self.error = self.nights = self.days = None
        self.raw,self.contexts = {},{}

    def bind(self,m):
        token = digest({k:v for k,v in m.items() if k!='klyuch'})
        if self.key is not None:
            require(token==self.key,'Changed C131 input')
            return
        self.raw,self.error = normalize(m['bary'])
        self.contexts = contexts(self.raw,self.error)
        self.first = pd.Timestamp(m['setka'][0])
        self.horizon = pd.Timestamp(m['setka'][-1])+STEP
        if self.error is not None:
            self.horizon = self.error[0]-pd.Timedelta(1-self.error[1],unit='ns')
        self.key = token

    def source(self,name):
        if name=='C131:DAY-S6':
            data = dict(crossings=pd.DataFrame(columns=CROSSINGS),evening=pd.DataFrame(columns=EVENING),
                        events=pd.DataFrame(columns=EVENT))
        else:
            if self.nights is None:
                stream = crossings(self.contexts,'S6',0)
                self.nights = evening(self.contexts,stream,'C118:S6-1',0,self.error)
            data = {k:v.copy(deep=True) for k,v in self.nights.items()}
        if name=='C131:REF118-S6':
            data['day_hours'] = pd.DataFrame(columns=HOURS)
        else:
            if self.days is None:
                self.days = generate(self.contexts,self.first,self.horizon)
            hours,day = self.days
            data['day_hours'] = hours.copy(deep=True)
            data['events'] = (pd.concat([day,data['events']],ignore_index=True) if len(day) and len(data['events'])
                              else day.copy() if len(day) else data['events'])
        return trace(data)


def central_result(market,name,*,cache=None,years=None,offset=0):
    partial = {}
    try:
        require(name in ALL_IDS[1:] and type(offset) is int and offset==0,'Name or offset')
        market,selected = boundary(market,years)
        if cache is None:
            cache = SourceCache()
        cache.bind(market)
        partial = cache.source(name)
        positions,orders = execute(cache,partial,name,cache.horizon)
        partial.update(trace(orders))
        if cache.error is not None:
            raise ValueError('C131 OHLCV DOMAIN_ERROR '+str(cache.error))
        book = assemble(market,positions)
        book.update(partial)
        evidence = context_tables(cache)
        book['source_native'] = evidence['source_native'][NATIVE].copy()
        book['source_common'] = evidence['source_common'][COMMON].copy()
        book['source_calendar'] = pd.DataFrame(dict(date=market['dni']))
        raw = {t:b[list(SOURCE_FIELDS)] for t,b in market['bary'].items()}
        meta = dict(policy_id=name,offset=offset,policy_years=selected,input_arrays=input_proof(market),
                    input_bar_inventory=input_inventory(market),source_digest=digest(raw),
                    feature_version='C131:T-S6:1')
        required_rates = {'rate_'+s+'_'+r for s in ('base','adjusted') for r in ('nominal','calendar')}
        require(set(market.get('c105_rate_evidence',{}))==required_rates,'Missing rates')
        view = attach(dict(market=market,tables=book,metadata=meta))
        return dict(views={'primary':view})
    except BaseException as e:
        e.c131_partial = partial
        if isinstance(cache,SourceCache) and cache.error is not None:
            e.c131_damage = cache.error[:4]
            e.c131_partial_ticker = cache.error[2]
        raise


def control(full,standard,original,descriptors):
    require(set(descriptors)=={'S5','S6'} and all(v['razmer']==1 for v in descriptors.values()),
            'Control coverage')
    for m in (full,standard,original):
        boundary(m,None)
    return control_result(full,standard,original,descriptors['S6'])


def callbacks(full,standard,original,descriptors):
    cache = SourceCache()
    operations = {ALL_IDS[0]:lambda:control(full,standard,original,descriptors)}
    def bound(name):
        return lambda:central_result(full,name,cache=cache)
    operations.update({name:bound(name) for name in ALL_IDS[1:]})
    return operations


def score_result(result,strategy):
    require(strategy=='S6','C131 S6 only')
    return reduce_scores(result,strategy)
