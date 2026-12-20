"""One exact candidate for C105, with no external data loaders."""
import hashlib
import io
import re

import numpy as np
import pandas as pd

FIRST = pd.Timestamp('2014-01-01')
LAST = pd.Timestamp('2021-12-30')
SWITCH = pd.Timestamp('2017-12-18')
KEYS = ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def recover(day):
    """Only on the already selected 2,921 days. No imputation or added dates beyond SWITCH."""
    check(isinstance(day, pd.Series) and day.dtype == np.dtype('float64')
          and isinstance(day.index, pd.DatetimeIndex) and day.index.dtype == np.dtype('datetime64[ns]')
          and day.index.equals(pd.date_range(FIRST, LAST)) and np.isfinite(day.to_numpy()).all(),
          'invalid RAW calendar')
    data = day.to_numpy(copy=True)
    mask = np.r_[True, data[1:] != data[:-1]]
    mask[day.index.get_loc(SWITCH)] = True
    dates = pd.DatetimeIndex(day.index.to_numpy()[mask])
    return pd.Series(data[mask], index=dates, dtype='float64')


def check_record(key, series, prov, view):
    from c102_provenance import digest
    record = view['artifacts']['c105_'+key]
    frame = pd.DataFrame(dict(date=series.index, nominal_rate=series.to_numpy()))
    check(type(record['rows']) is int and record['rows'] == len(frame)
          and record['columns'] == list(frame.columns)
          and record['dtypes'] == list(map(str, frame.dtypes)), key+' shape')
    check(re.fullmatch(r'id_[a-f0-9]+_[a-f0-9]{32}/primary/c105_'+key+r'\.parquet', record['path']),
          key+' path')
    wire = io.BytesIO()
    frame.to_parquet(wire, index=False)
    check(hashlib.sha256(wire.getvalue()).hexdigest() == record['sha256'], key+' file SHA')
    actual = digest(series)
    check(view['metadata']['rate_evidence_schema'][key] ==
          dict(dtype=str(series.dtype), name=series.name, index_name=series.index.name, sha256=actual)
          and actual == prov['selected_sources'][key] == prov['rate_view']['selected_hashes'][key],
          key+' digest')


def verify_rates(day, prov, view):
    """Caller authenticates the ID, role, paths, and metadata before supplying this narrow view."""
    import c105_rates as rates
    import c_dannye as data
    proof = rates.proof()
    meta = view['metadata']
    check(meta['rate_view_proof'] == proof and meta['rate_view_id'] == rates.VIEW
          and prov['rate_view'] == dict(proof, selected_hashes={k:prov['selected_sources'][k] for k in KEYS}),
          'rate contract')
    nominal = recover(day)
    check_record(KEYS[0], nominal, prov, view)
    adjusted = rates.adjust_nominal(nominal)
    before = data._v_kalendar(nominal, FIRST, LAST)
    check(np.array_equal(before.to_numpy().view('uint64'), day.to_numpy().view('uint64')),
          'RAW forward conversion')
    after = data._v_kalendar(adjusted, FIRST, LAST)
    for k, s in zip(KEYS[1:], (adjusted, before, after)):
        check_record(k, s, prov, view)
    return nominal
