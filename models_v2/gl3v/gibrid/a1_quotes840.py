"""A1 frozen-cut issue generator. Source reader belongs to the guarded caller."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from . import a1_bank840 as bank, a1_process840 as process, a1_head840 as head
from .a1_native840 import NAMES, H, block as native_block
from .own_lj_io import packet


def blocks(year):
    if year not in (2016, 2018):
        raise ValueError('DEV_ENDPOINT_ONLY')
    return list(pd.period_range('2015Q1', f'{year-1}Q4', freq='Q'))+[pd.Period(str(year), freq='Y')]


def parameter_arrays(model):
    result = {k: model[k] for k in ('cut', 'names', 'counts', 'active', 'ell', 'state_cold', 'ready')}
    for key in ('pi', 'civil_counts', 'pair_i', 'pair_next_date', 'pair_e', 'pair_age', 'pair_en',
                'pair_reward', 'pair_weight', 'pair_D', 'filtered_counts'):
        if key in model:
            result[key] = model[key]
    if model['ready']:
        result.update({'kernel_'+k: v for k, v in model['kernel'].items()})
    else:
        result['cold_reason'] = np.array(model['cold_reason'])
    return result


def version_hashes(cut, parameters, s, h, mu, lj, state, last_date, ready):
    output = np.empty(lj.shape, dtype='U64')
    for t, origin in enumerate(s):
        for i in range(17):
            value = dict(cut=str(cut), parameters=parameters, origin=str(origin), h=h, i=i,
                mu=[float(v).hex() if known else 'UNKNOWN' for v, known in zip(mu[t, i], np.isfinite(mu[t, i]))],
                LJ=float(lj[t, i]).hex(), state=state[t, i].tolist(), last_date=str(last_date[t, i]),
                ready=bool(ready[t, i]))
            output[t, i] = sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return output


def replay(frame, tag, year, records):
    if {'full': 2016, 'T2019': 2018}.get(tag) != year or tuple(sorted(frame.ticker.unique())) != NAMES:
        raise ValueError('FIXED_DEV_BRANCH17')
    dates, values = [], []
    for name in NAMES:
        rows = frame[frame.ticker == name]
        dates.append(rows.date.to_numpy('datetime64[D]'))
        values.append(rows.rv.to_numpy(float))
    libraries = {h: [] for h in H}
    for block in blocks(year):
        cut, end = np.datetime64(block.start_time, 'D'), np.datetime64(block.end_time, 'D')
        pdays = [d[d < cut] for d in dates]
        pvalues = [q[d < cut] for d, q in zip(dates, values)]
        model = process.fit(NAMES, pdays, pvalues, cut)
        params = parameter_arrays(model)
        params_sha = sha256(packet(params)).hexdigest()
        civil = np.arange(cut, end+np.timedelta64(1, 'D'), dtype='datetime64[D]')
        issued = process.query(model, dates, values, civil)
        warm = 'Q' in str(block)
        native = native_block(records, tag, str(block), False)
        s = native[0]['s']
        at = civil.searchsorted(s)
        if (at >= len(civil)).any() or not np.array_equal(civil[at], s):
            raise ValueError('NATIVE_AXIS_OUTSIDE_CIVIL')
        ready = issued['reason'][at] == 0
        outputs = []
        for hi, h in enumerate(H):
            mu, lj = issued['mu'][at, :, :, hi], native[hi]['LJ']
            x = np.full((len(s), 17, 3), np.nan)
            if ready.any():
                x[ready] = head.features(mu[ready], lj[ready])
            quote_sha = version_hashes(cut, params_sha, s, h, mu, lj,
                                       issued['state'][at], issued['last_date'][at], ready)
            arrays = dict(tag=np.array(tag), block=np.array(str(block)), h=np.array(h), names=np.array(NAMES),
                cut=np.array(cut), end=np.array(end), s=s, query_LJ=lj, query_mu=mu, query_x=x,
                query_ready=ready, query_state=issued['state'][at], query_last_date=issued['last_date'][at],
                query_quote_sha=quote_sha, civil_s=civil, civil_mu=issued['mu'][:, :, :, hi],
                civil_reason=issued['reason'], civil_state=issued['state'], civil_last_date=issued['last_date'],
                parameter_sha=np.array(params_sha), source_native_sha=np.array(native[hi]['source_sha']),
                **{'process_'+k: v for k, v in params.items()}, **bank.gather(libraries[h], cut))
            arrays.update(bank.potential(arrays))
            outputs.append((native[hi]['key'], arrays))
        # Freeze every current quote before inspecting target-derived teacher metadata.
        for key, arrays in outputs:
            yield key, arrays
        if warm:
            native = native_block(records, tag, str(block), True)
            target = np.stack([r['v'] for r in native], axis=2)
            mask = ready & np.logical_and.reduce([r['mask'] for r in native])
            mask &= (target[:, :, 2] <= end) & ~np.isnat(target).any(axis=2)
            mask &= (s[:, None] < target[:, :, 0]) & (target[:, :, 0] < target[:, :, 1])
            mask &= target[:, :, 1] < target[:, :, 2]
            for hi, h in enumerate(H):
                key, arrays = outputs[hi]
                bank.append(libraries[h], arrays, mask, target, key, arrays['query_quote_sha'])
