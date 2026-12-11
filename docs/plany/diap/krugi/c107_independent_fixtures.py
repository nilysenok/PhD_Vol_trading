"""Synthetic-only lifecycle fixtures and explicit completed-artifact resealing."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import c104_artifacts as artifacts


def lifecycle_callbacks():
    from c107_independent_pipeline import central_result, R_YEARS
    from c107_independent_stage import NAMES, VIEWS
    frames = {}
    day = pd.Timestamp('2015-01-05')
    for i in range(17):
        times = pd.date_range(day+pd.Timedelta(hours=10), periods=14, freq='10min')
        frames[f'T{i:02d}'] = pd.DataFrame(dict(vremya=times, open=100., high=100.,
                                                low=100., close=100., volume=1., div=0.))
    market = dict(bary=frames, bumagi=list(frames), stavka=pd.Series(.1, index=[day]))
    callbacks = {name: lambda n=name: central_result(market, n, years=R_YEARS) for name in NAMES}
    def control():
        value = central_result(market, 'S5-1', years=R_YEARS)['views']['primary']
        return dict(views={view: value for view in VIEWS})
    callbacks.update(control_S5=control, control_S6=control)
    return callbacks


def reseal(root):
    """Simulate a malicious writer updating every integrity seal; never used by CHECK."""
    root = Path(root)
    path = root/'lifecycle.jsonl'
    events = [json.loads(line) for line in path.read_text().splitlines()]
    for event in events:
        if event['status'] == 'SUCCESS':
            manifest_path = root/event['manifest']
            manifest = json.loads(manifest_path.read_text())
            for view in manifest['views'].values():
                for record in view['artifacts'].values():
                    table_path = root/record['path']
                    frame = pd.read_parquet(table_path)
                    record.update(sha256=artifacts.file_sha(table_path), rows=len(frame),
                                  columns=list(frame.columns), dtypes=[str(x) for x in frame.dtypes])
            manifest_path.write_text(artifacts.canonical(manifest)+'\n')
            event['manifest_sha256'] = artifacts.file_sha(manifest_path)
    terminal = events.pop()
    prefix = ''.join(artifacts.canonical(event)+'\n' for event in events).encode()
    completion = dict(lifecycle_prefix_sha256=hashlib.sha256(prefix).hexdigest(),
                      lifecycle_prefix_size=len(prefix), attempts=artifacts.lifecycle_attempts(events),
                      inventory=artifacts.tree_inventory(root))
    (root/'completion.json').write_text(artifacts.canonical(completion)+'\n')
    terminal.update(completion_sha256=artifacts.file_sha(root/'completion.json'),
                    result_sha256=artifacts.file_sha(root/'result.json'))
    path.write_bytes(prefix+(artifacts.canonical(terminal)+'\n').encode())


def lifecycle_provenance():
    from c104_provenance import target_snapshot
    root = Path(__file__).resolve().parents[4]
    return dict(synthetic=True, target_csv=target_snapshot(root/'docs/plany/diap/celi_chestnyj.csv'))


import c107_independent_fit as oracle


def xor_train(repetitions=100):
    rows, targets = [], []
    # First feature permits nonzero root gain, feature1 splits both children.
    for a, b, target in [(0, 0, -900), (0, 7, 100),
                          (7, 0, 200), (7, 7, 1600)]:
        for _ in range(repetitions):
            rows.append([a, b, a, 3, 3, 3, 3, 3])
            targets.append(target)
    return rows, targets



def teacher_fixture():
    import pandas as pd
    times = pd.to_datetime(['2014-12-29 10:00', '2014-12-30 10:00',
                            '2015-01-02 10:00', '2015-01-02 12:00',
                            '2015-01-02 18:00', '2015-01-05 10:00',
                            '2015-01-05 12:00'])
    raw = pd.DataFrame(dict(vremya=times, open=100., high=100., low=100.,
                            close=100., volume=1., div=[0, 0, 0, 0, 0, .01, 0]))
    calendar = pd.to_datetime(['2014-12-29', '2014-12-30', '2015-01-02',
                               '2015-01-03', '2015-01-05'])
    rates = pd.Series(.365, index=calendar)
    return raw, calendar, rates



def features_fixture():
    import pandas as pd
    day = pd.Timestamp('2015-01-05')
    frames, levels = {}, {}
    for i in range(17):
        ticker = 'T%02d' % i
        times = pd.date_range(day + pd.Timedelta(hours=10), periods=14, freq='10min')
        price = 100. + i / 10 + np.arange(14) / 100
        frames[ticker] = pd.DataFrame(dict(vremya=times, open=price, high=price,
                                           low=price, close=price, volume=1., div=0.))
        levels[ticker] = dict(P=101., A=2., Q0=100., S1=99., S2=98., R1=103., R2=104.)
    return frames, levels, day



def training_fixture(name='S5-1', count=1000):
    import pandas as pd
    frame = pd.DataFrame(dict(sample_id=[f'{i:05d}' for i in range(count)],
                              signal_time=pd.date_range('2014-01-02', periods=count, freq='2h'),
                              ticker=['T00'] * count, centre_id=name,
                              label_end=pd.Timestamp('2014-12-30'),
                              y_exc=[.002 if i % 2 else -.001 for i in range(count)],
                              defined=True))
    for i in range(8):
        frame['x'+str(i)] = 0.
    return frame



def execution_fixture(name):
    import pandas as pd
    frames, levels, day = features_fixture()
    model = dict(f0=70000000 if name.endswith('-2') else 200000,
                 trees=[{'leaf': 0}] * 32, n=1000, stages=32, min_leaf=100, trace=[])
    fits = {2015: dict(valid=True, model=model)}
    opportunities = []
    for ticker, raw in frames.items():
        raw.loc[12, 'close'] = 98.
        row = dict(ticker=ticker, day=day, signal_bar=11,
                   signal_time=day+pd.Timedelta(hours=12), ready=True, eligible=True,
                   reason='ready', score_ticks=model['f0'], model_year=2015,
                   lower=99., target=math.inf if name.endswith('-3') else 110.,
                   deadline_days=2 if name.endswith('-2') else 3, joint_ready=True)
        row.update({'x'+str(i): 0. for i in range(8)})
        row.update({'b'+str(i): v for i, v in enumerate(oracle.bin_features([[0.]*8])[0])})
        opportunities.append(row)
    return frames, pd.DataFrame(opportunities), fits



def rank_snapshot_fixture(joint=True):
    frames, opportunities, fits = execution_fixture('S5-3')
    dates = pd.to_datetime(['2015-12-31 11:50', '2015-12-31 12:00', '2015-12-31 12:10',
                            '2016-01-04 11:50', '2016-01-04 12:00', '2016-01-04 12:10',
                            '2016-01-20 11:50'])
    for ticker in frames:
        frames[ticker] = pd.DataFrame(dict(vremya=dates, open=100., high=100., low=100.,
                                           close=100., volume=[1, 1, 1, 1, 1, 1, 0]))
    first = dict(feature=0, boundary=3, left={'leaf': 0}, right={'leaf': 200000})
    fits[2015]['model']['trees'] = [first]+[{'leaf': 0}]*31
    fits[2016] = dict(valid=False, model=None)
    rows = []
    for _, row in opportunities.iterrows():
        start = row.to_dict()
        start.update(day=dates[0].normalize(), signal_time=dates[0]+pd.Timedelta(minutes=10),
                     signal_bar=0, lower=90., target=np.inf)
        rows.append(start)
        later = dict(start, day=dates[3].normalize(), signal_time=dates[3]+pd.Timedelta(minutes=10),
                     signal_bar=3, model_year=2016, score_ticks=None, eligible=False, joint_ready=joint)
        later['b0'] = 7 if 1 <= int(row['ticker'][1:]) <= 9 else 0
        rows.append(later)
    return frames, pd.DataFrame(rows), fits


def positive_market():
    dates = list(pd.bdate_range('2014-01-02', periods=125))+list(pd.bdate_range('2015-01-05', periods=5))
    frames = {}
    times = pd.DatetimeIndex([day+pd.Timedelta(hours=10, minutes=10*j) for day in dates for j in range(14)])
    slots = np.tile(np.arange(14), len(dates))
    opens = np.where(slots == 12, 99., np.where(slots == 13, 101., 100.))
    closes = np.where(slots == 11, 99., np.where(slots == 12, 101., 100.))
    for i in range(17):
        frames[f'T{i:02d}'] = pd.DataFrame(dict(vremya=times, den=times.normalize(),
            open=opens.copy(), high=101., low=99., close=closes.copy(), volume=1., div=0.))
    return dict(bary=frames, bumagi=list(frames), stavka=pd.Series(0., index=pd.DatetimeIndex(dates)))


def acceptance_market():
    market = positive_market()
    for i, raw in enumerate(market['bary'].values()):
        slots = np.tile(np.arange(14), len(raw)//14)
        raw['open'] = np.where(slots == 12, 100. if i < 13 else 101.5, 100.5)
        raw['close'] = np.where(slots == 11, 101., 100.5)
        raw['high'], raw['low'] = 102., 99.
    return market


def positive_callbacks(pipeline):
    from c107_independent_book import assemble
    from c107_independent_stage import NAMES, VIEWS
    from c107_independent_pipeline import R_YEARS
    value_market, accept_market = positive_market(), acceptance_market()
    def candidate(name):
        return pipeline(accept_market if name.endswith('-2') else value_market, name, years=R_YEARS)
    callbacks = {name: lambda n=name: candidate(n) for name in NAMES}
    def control():
        # Explicit injected cash reference; candidate paper/fit/action/reducers are real.
        positions = {t: np.zeros(len(raw)) for t, raw in value_market['bary'].items()}
        view = dict(market=value_market, tables=assemble(value_market, positions),
                    metadata=dict(synthetic_reference='injected all-cash; legacy E not exercised'))
        return dict(views={key: view for key in VIEWS})
    callbacks.update(control_S5=control, control_S6=control)
    return callbacks
