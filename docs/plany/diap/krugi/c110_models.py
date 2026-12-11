"""Annual strict-purge C110 dual RETURN/utility and exact nested shrinkage."""
from fractions import Fraction
import hashlib
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c110_numeric import bin_features, integer, target_ticks
from c110_spec import MIN_TRAIN, centre
from c110_trees import fit_integer, predict_integer
from c110_persistence import exact_string


def utility_integer(value):
    return exact_string(value) if isinstance(value, str) else integer(value)


def selected_samples(papers, cutoff, strategy):
    if papers.empty:
        return papers.copy()
    mask = ((papers.strategy == strategy)&
            (pd.to_datetime(papers.signal_time) >= pd.Timestamp('2014-01-01'))&
            (pd.to_datetime(papers.label_end) < cutoff))
    if 'status' in papers:
        mask &= papers.status == 'closed'
    selected = papers.loc[mask].sort_values(
        ['signal_time', 'ticker', 'sample_id'], kind='stable').copy()
    if selected.sample_id.duplicated().any():
        raise ValueError('Duplicate whole paper ID; clones cannot supply support')
    x = selected[[f'x{i}' for i in range(4)]].to_numpy(float)
    bin_features(x)
    target_ticks(selected.y_exc.to_numpy(float))
    for value in selected.utility:
        utility_integer(value)
    return selected.reset_index(drop=True)


def exact_mean(total, count):
    return Fraction(integer(total), integer(count))


def cell_id(row):
    return 2*int(float(row['x1']) >= 4.)+int(float(row['x0']) >= .5)


def shrink_fit(selected, strength):
    strength = integer(strength)
    if strength not in (50, 100, 200):
        raise ValueError('Unknown preregistered shrinkage strength')
    ticks = target_ticks(selected.y_exc.to_numpy(float))
    total, n = sum(ticks), len(ticks)
    prior = Fraction(total, n)
    counts, sums, members = [0]*4, [0]*4, {}
    for row, tick in zip(selected.to_dict('records'), ticks):
        c, ticker = cell_id(row), str(row['ticker'])
        counts[c], sums[c] = counts[c]+1, sums[c]+tick
        record = members.setdefault(ticker, [[0, 0] for _ in range(4)])[c]
        record[0], record[1] = record[0]+1, record[1]+tick
    cells = []
    for count, value in zip(counts, sums):
        mean = (value+strength*prior)/(count+strength)
        cells.append(dict(n=count, sum=value, numerator=mean.numerator, denominator=mean.denominator))
    papers = {}
    for ticker, records in sorted(members.items()):
        papers[ticker] = []
        for c, (count, value) in enumerate(records):
            mean = Fraction(cells[c]['numerator'], cells[c]['denominator'])
            theta = (value+strength*mean)/(count+strength)
            papers[ticker].append(dict(n=count, sum=value, numerator=theta.numerator,
                                       denominator=theta.denominator))
    return dict(n=n, sum=total, strength=strength, prior_numerator=prior.numerator,
                prior_denominator=prior.denominator, cells=cells, paper_cells=papers)


def fit_snapshot(papers, name, year, *, shrinkage=100):
    specification = centre(name)
    if specification['mechanism'] == 3:
        raise ValueError('M3 must not request labels or fit')
    cutoff = pd.Timestamp(year=int(year), month=1, day=1)
    selected = selected_samples(papers, cutoff, specification['strategy'])
    ids = selected.sample_id.tolist() if len(selected) else []
    snapshot = dict(name=name, year=int(year), cutoff=cutoff, selected_ids=ids,
        n=len(ids), status='COLD_TRAIN' if len(ids) < MIN_TRAIN else 'VALID', model=None)
    if len(ids) >= MIN_TRAIN:
        if specification['mechanism'] == 1:
            bins = bin_features(selected[[f'x{i}' for i in range(4)]].to_numpy(float))
            y = target_ticks(selected.y_exc.to_numpy(float))
            u = [1000000*utility_integer(value) for value in selected.utility]
            snapshot['model'] = dict(Y=fit_integer(bins, y), U=fit_integer(bins, u))
        elif specification['mechanism'] == 2:
            snapshot['model'] = shrink_fit(selected, shrinkage)
        else:
            raise ValueError('M3 has no model or fit')
    snapshot['model_id'] = hashlib.sha256(canonical(snapshot).encode()).hexdigest()
    return snapshot


def fit_years(papers, name, years=None, calendar=None, *, shrinkage=100):
    if centre(name)['mechanism'] == 3:
        raise ValueError('M3 must not request labels/fit')
    if years is None:
        times = pd.DatetimeIndex(calendar if calendar is not None else papers.signal_time)
        years = sorted(set(int(x) for x in times.year if x >= 2015))
    if len(set(years)) != len(years) or any(integer(y) < 2015 for y in years):
        raise ValueError('Unique observed/given years>=2015 required')
    return {int(year): fit_snapshot(papers, name, year, shrinkage=shrinkage) for year in years}


def predict(snapshot, event):
    x = np.asarray([[float(event[f'x{i}']) for i in range(4)]])
    bins = bin_features(x)
    if snapshot['status'] == 'COLD_TRAIN':
        if snapshot['n'] >= MIN_TRAIN or snapshot['model'] is not None:
            raise ValueError('Invalid cold snapshot')
        return dict(mode='COLD_B0', admitted=True, FY=None, FU=None,
                    numerator=None, denominator=None)
    if snapshot['status'] != 'VALID' or snapshot['n'] < MIN_TRAIN:
        raise ValueError('Invalid model state is not cold backoff')
    model = snapshot['model']
    if centre(snapshot['name'])['mechanism'] == 1:
        fy, fu = predict_integer(model['Y'], bins)[0], predict_integer(model['U'], bins)[0]
        return dict(mode='VALID_PAIR', FY=fy, FU=fu, admitted=fy > 150000 and fu > 0,
                    numerator=None, denominator=None)
    c, ticker = cell_id(event), str(event['ticker'])
    value = model['paper_cells'].get(ticker, model['cells'])[c]
    numerator, denominator = integer(value['numerator']), integer(value['denominator'])
    if denominator <= 0:
        raise ValueError('Invalid rational denominator')
    return dict(mode='VALID_SHRINK', numerator=numerator, denominator=denominator,
                admitted=numerator > 150000*denominator, FY=None, FU=None)
