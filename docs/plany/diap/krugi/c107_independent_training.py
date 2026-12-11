"""Independent annual sample availability and model fit, no author wrappers."""
import numpy as np
import pandas as pd
from c107_independent_fit import bin_features, fit_histogram, target_ticks


def fit_year(samples, name, year):
    cutoff = pd.Timestamp(year=int(year), month=1, day=1)
    selected = samples.loc[(samples['centre_id'] == name) & samples['defined'] &
                           (pd.to_datetime(samples['signal_time']) >= pd.Timestamp('2014-01-01')) &
                           (pd.to_datetime(samples['label_end']) < cutoff)].copy()
    selected = selected.sort_values(['signal_time', 'ticker', 'centre_id'], kind='stable')
    matrix = selected[['x'+str(i) for i in range(8)]].to_numpy(dtype=float)
    labels = selected['y_exc'].to_numpy(dtype=float)
    n = len(selected)
    positive = int(sum(labels > 0))
    negative = int(sum(labels <= 0))
    result = dict(valid=False, reason='', cutoff=cutoff,
                  selected_ids=selected['sample_id'].tolist(),
                  label_ends=selected['label_end'].tolist(), model=None, n=n,
                  positive_count=positive, negative_count=negative)
    if not np.isfinite(matrix).all() or not np.isfinite(labels).all():
        result['reason'] = 'nonfinite'
        result['positive_count'] = result['negative_count'] = 0
    elif n < 1000:
        result['reason'] = 'minimum_train'
    elif name.endswith('-2') and min(positive, negative) < 200:
        result['reason'] = 'class_minimum'
    else:
        result['model'] = fit_histogram(bin_features(matrix), target_ticks(labels, name.endswith('-2')))
        result['valid'] = True
        result['reason'] = 'ready'
    return result
