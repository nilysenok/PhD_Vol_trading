"""Lossless model/label journals; never trains or reads external inputs."""
import hashlib
import numbers
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c107_models import bin_features, target_ticks

TRAIN_COLUMNS = ['year', 'selected_order', 'sample_id', 'signal_time', 'ticker', 'centre_id',
                 'label_end', 'y_exc', 'target_ticks', *[f'x{i}' for i in range(8)],
                 *[f'b{i}' for i in range(8)]]
INTEGER_COLUMNS = {'year', 'model_year', 'bar', 'signal_bar', 'entry_bar', 'exit_bar',
                   'campaign', 'campaign_id', 'selected_order', 'window_start', 'window_end',
                   'deadline_days', *[f'b{i}' for i in range(8)]}


def empty_training():
    result = pd.DataFrame({key: pd.Series(dtype='object') for key in TRAIN_COLUMNS})
    for key in ('signal_time', 'label_end'):
        result[key] = pd.Series(dtype='datetime64[ns]')
    for key in ('y_exc', *[f'x{i}' for i in range(8)]):
        result[key] = pd.Series(dtype='float64')
    for key in ('year', 'selected_order', *[f'b{i}' for i in range(8)]):
        result[key] = pd.Series(dtype='int64')
    return result


def persisted(frame):
    out = frame.copy()
    for column in INTEGER_COLUMNS.intersection(out.columns):
        out[column] = integer_column(out[column])
    for column in out.select_dtypes(include='object'):
        if any(isinstance(x, (dict, list, tuple, np.ndarray)) for x in out[column]):
            out[column] = out[column].map(lambda x: canonical(x)
                if isinstance(x, (dict, list, tuple, np.ndarray)) else x)
        else:
            out[column] = scalar_column(out[column])
    return out


def integer_column(series):
    values = series[series.notna()].tolist()
    for value in values:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or int(value) != value or not -2**63 <= int(value) < 2**63):
            raise ValueError('Nonintegral/out-of-range integer journal field: '+str(series.name))
    return series.astype('Int64' if series.isna().any() else 'int64')


def scalar_column(series):
    values = series[series.notna()].tolist()
    if not values:
        return series
    nullable = series.isna().any()
    if all(isinstance(x, (bool, np.bool_)) for x in values):
        return series.astype('boolean' if nullable else bool)
    if all(isinstance(x, numbers.Integral) for x in values):
        if max(abs(int(x)) for x in values) < 2**63:
            return series.astype('Int64' if nullable else 'int64')
        return series.map(lambda x: str(int(x)) if pd.notna(x) else None)
    if all(isinstance(x, numbers.Real) for x in values):
        return series.astype('float64')
    if all(isinstance(x, (pd.Timestamp, np.datetime64)) for x in values):
        return pd.to_datetime(series)
    return series


def model_training(samples, fit, name, year):
    ids = fit['selected_ids']
    if not ids:
        return empty_training()
    selected = samples.set_index('sample_id', drop=False).loc[ids].copy().reset_index(drop=True)
    selected['year'], selected['selected_order'] = int(year), np.arange(len(selected))
    x = selected[[f'x{i}' for i in range(8)]].to_numpy(float)
    finite = np.isfinite(x).all(axis=1)
    bins = np.full(x.shape, -1, dtype=np.int16)
    bins[finite] = bin_features(x[finite])
    for i in range(8):
        selected[f'b{i}'] = bins[:, i]
    selected['target_ticks'] = [str(target_ticks([value], binary=name.endswith('-2'))[0])
        if np.isfinite(value) else None for value in selected.y_exc.to_numpy(float)]
    return selected[TRAIN_COLUMNS]


def model_tables(samples, fits, name):
    years, trees, training = [], [], []
    for year, fit in sorted(fits.items()):
        model = fit['model']
        encoded = canonical(model)
        digest = hashlib.sha256(encoded.encode()).hexdigest() if model is not None else None
        years.append(dict(year=int(year), valid=fit['valid'], reason=fit['reason'], n=fit['n'],
            positive_count=fit['positive_count'], negative_count=fit['negative_count'],
            fit_id=fit['fit_id'], model_sha256=digest))
        trees.append(dict(year=int(year), model_json=encoded))
        training.append(model_training(samples, fit, name, year))
    return dict(model_years=pd.DataFrame(years), model_trees=pd.DataFrame(trees),
        model_training=pd.concat(training, ignore_index=True) if training else empty_training())


def calendar_table(market):
    calendar = pd.DatetimeIndex(market['dni'])
    gaps = np.ones(len(calendar))
    if len(calendar) > 1:
        gaps[1:] = np.diff(calendar.to_numpy()).astype('timedelta64[D]').astype(float)
    return pd.DataFrame(dict(date=calendar, cal=gaps,
                            annual_rate=market['stavka'].reindex(calendar).to_numpy(float)))
