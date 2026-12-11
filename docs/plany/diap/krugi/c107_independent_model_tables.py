"""Independent annual snapshot/selected-input serialization, no author wrappers."""
import hashlib
import json
import math
import pandas as pd
from c107_independent_fit import bin_features, target_ticks
from c107_independent_training import fit_year

TRAIN_COLUMNS = ['year', 'selected_order', 'sample_id', 'signal_time', 'ticker', 'centre_id',
                 'label_end', 'y_exc', 'target_ticks']+['x'+str(i) for i in range(8)]+['b'+str(i) for i in range(8)]


def _selected(papers, name, year):
    return papers.loc[(papers['centre_id'] == name) & papers['defined'].astype(bool) &
                      (pd.to_datetime(papers['signal_time']) >= pd.Timestamp('2014-01-01')) &
                      (pd.to_datetime(papers['label_end']) < pd.Timestamp(year, 1, 1))].sort_values(
                          ['signal_time', 'ticker', 'centre_id'], kind='stable')


def fit_tables(papers, name, years):
    fits, summaries, serialized, rows = {}, [], [], []
    for year in years:
        fit = fit_year(papers, name, year)
        fits[year] = fit
        chosen = _selected(papers, name, year)
        text = json.dumps(fit['model'], sort_keys=True, separators=(',', ':'))
        summary = {k: fit[k] for k in ('valid', 'reason', 'n', 'positive_count', 'negative_count')}
        summary.update(year=year, fit_id=f'{name}:{year}',
                       model_sha256=hashlib.sha256(text.encode()).hexdigest() if fit['valid'] else None)
        summaries.append(summary)
        serialized.append(dict(year=year, model_json=text))
        for order, (_, sample) in enumerate(chosen.iterrows()):
            record = sample.to_dict()
            vector = [float(sample['x'+str(i)]) for i in range(8)]
            finite = all(math.isfinite(x) for x in vector) and math.isfinite(float(sample['y_exc']))
            bins = bin_features([vector])[0] if finite else [-1]*8
            ticks = target_ticks([sample['y_exc']], name.endswith('-2'))[0] if finite else None
            record.update(year=year, selected_order=order, target_ticks=None if ticks is None else str(ticks),
                          **{'b'+str(i): b for i, b in enumerate(bins)})
            rows.append(record)
    training = pd.DataFrame(rows, columns=TRAIN_COLUMNS)
    for column in ('signal_time', 'label_end'):
        training[column] = pd.to_datetime(training[column])
    for column in ['y_exc']+['x'+str(i) for i in range(8)]:
        training[column] = training[column].astype('float64')
    for column in ['year', 'selected_order']+['b'+str(i) for i in range(8)]:
        training[column] = training[column].astype('int64')
    tables = dict(model_years=pd.DataFrame(summaries), model_trees=pd.DataFrame(serialized),
                  model_training=training)
    return fits, tables
