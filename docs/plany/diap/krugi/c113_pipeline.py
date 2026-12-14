"""C113 background scoring and frozen B0 execution on independent actual books."""
import pandas as pd
from c102_provenance import digest
from c104_book import assemble, score_result
from c106_book import input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c110_execution import simulate
from c110_spec import SOURCE_FIELDS
from c112_book import SourceCache as Native, control_result, context_tables, tagged
from c113_training import Training, PRED

CENTRES = tuple(f'C113:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS = ('C113:CTRL-S5','C113:CTRL-S6')
R_YEARS = tuple(range(2015,2022))


class SourceCache(Native):
    def __init__(self):
        super().__init__()
        self.training = {}

    def prepare(self, market, name):
        strategy = name[5:7]
        generated = self.source(market,strategy,name)
        if strategy not in self.training:
            self.training[strategy] = Training(market,self.contexts,generated,name)
        return self.training[strategy],generated


def actual(market, training, generated, mechanism):
    order = pd.concat([part['events'] for part in generated.values()],ignore_index=True)
    order = order.sort_values(['signal_time','ticker','source_id'])
    predictions = training.predictions = {}
    for r in order.itertuples():
        predictions[r.source_id] = training.predict(r,mechanism)
    ledger,positions = [],{}
    for ticker,ctx in training.contexts.items():
        events = generated[ticker]['events'].copy()
        events['admission_ready'] = [predictions[key][-2] for key in events.source_id]
        result = simulate(ctx,dict(events=events),'B0-'+training.strategy)
        positions[ticker] = result['position']
        ledger.append(tagged(result['ledger'],ticker))
        for key in result['instructions'].source_id:
            predictions[key][-1] = True
    tables = assemble(market,positions)
    tables.update(training.tables())
    tables['events'] = order.sort_values(['ticker','bar']).reset_index(drop=True)
    populated = [table for table in ledger if len(table)]
    tables['ledger'] = pd.concat(populated or ledger[:1],ignore_index=True)
    tables['predictions'] = pd.DataFrame(list(predictions.values()),columns=PRED)
    tables['source_calendar'] = pd.DataFrame(dict(date=pd.DatetimeIndex(market['dni'])))
    return tables


def _central(market,name,cache,years):
    if name not in CENTRES:
        raise ValueError('Unknown C113 centre')
    if 'dni' not in market or len(market['dni'])==0:
        raise ValueError('Missing financial calendar')
    dates = pd.DatetimeIndex(market['dni'])
    expected = pd.DatetimeIndex(sorted(set().union(
        *(set(pd.DatetimeIndex(b.vremya).normalize()) for b in market['bary'].values()))))
    if dates.tz is not None or dates.hasnans or not expected.equals(dates):
        raise ValueError('Financial calendar disagrees with raw dates')
    market = prepare_market_boundary(market)
    actual_years = {int(y) for y in dates.year if y>=2015}
    calendar = sorted(actual_years) if years is None else list(years)
    if (any(type(y) is not int for y in calendar) or len(calendar)!=len(actual_years)
            or set(calendar)!=actual_years):
        raise ValueError('Missing or extra policy years')
    training,generated = cache.prepare(market,name)
    tables = actual(market,training,generated,int(name[-1]))
    tables.update(context_tables(cache,generated))
    raw = {t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
    view = dict(tables=tables, market=market, metadata=dict(policy_id=name,owner=training.owner,
        policy_years=list(map(int,calendar)), input_arrays=input_proof(market),
        input_bar_inventory=input_inventory(market),source_digest=digest(raw),
        support_counts=training.counts.copy(),fit_requests=len(training.snapshots),
        teacher_requests=len(training.examples),trained_snapshots=sum(
            s['status']=='VALID' for s in training.snapshots.values())))
    rate_evidence(view)
    return dict(views={'primary':view})


def central_result(market,name,*,cache=None,years=None):
    cache = SourceCache() if cache is None else cache
    try:
        return _central(market,name,cache,years)
    except BaseException as error:
        if name in CENTRES and name[5:7] in cache.training:
            training = cache.training[name[5:7]]
            error.c113_partial = training.tables()
            error.c113_partial['predictions'] = pd.DataFrame(list(training.predictions.values()),columns=PRED)
        raise


def callbacks(full,standard,original,descriptors):
    cache = SourceCache()
    result = {n:lambda name=n:central_result(full,name,cache=cache,years=R_YEARS) for n in CENTRES}
    for control in CONTROL_IDS:
        result[control] = lambda s=control[-2:]:control_result(full,standard,original,descriptors[s])
    return result
