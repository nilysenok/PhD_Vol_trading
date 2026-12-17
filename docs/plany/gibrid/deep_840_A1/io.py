"""Exact54 packet reader, called only after io_guard.preflight, no raw source scan."""
from hashlib import sha256
import numpy as np
from models_v2.gl3v.gibrid.a1_input840 import ROOT
from models_v2.gl3v.gibrid.a1_head_guard840 import INPUT, OUT, opaque
from models_v2.gl3v.gibrid.a1_native840 import NATIVE

SHARED = ('tag', 'block', 'h', 'cut', 'names', 's', 'query_LJ', 'query_x', 'query_ready')


def hash_values(value):
    return sha256(np.ascontiguousarray(value, dtype='<f8').tobytes()).hexdigest()


def checked(path, record, key):
    if record['file'] != key+'.npz' or path.name != record['file'] or opaque(path) != record['sha256']:
        raise ValueError('A1_DEEP_ARRAY_CHANGED_BEFORE_DECODE:'+key)


def load(key, process, head_record, reference, native_record, exposure):
    paths = (INPUT/process['file'], OUT/head_record['file'], NATIVE/native_record['file'])
    for path, row in zip(paths, (process, head_record, native_record)):
        checked(path, row, key)
    from models_v2.gl3v.gibrid.a1_quality_io840 import load as quality_load
    names, s, y, forecasts = quality_load(key, reference, head_record)
    if hash_values(y) != exposure['labels_sha256'] or list(forecasts) != exposure['rules']:
        raise ValueError('A1_DEEP_EXACT_QUALITY_LABEL_EXPOSURE')
    if {r: hash_values(v) for r, v in forecasts.items()} != exposure['forecasts_sha256']:
        raise ValueError('A1_DEEP_EXACT_QUALITY_FORECAST_EXPOSURE')
    with np.load(paths[0], allow_pickle=False) as data:
        selected = set(SHARED) | {'query_mu', 'query_state', 'query_last_date', 'train_s', 'train_v', 'train_i'}
        selected |= {k for k in data.files if k.startswith('process_')}
        quote = {k: data[k].copy() for k in selected}
    with np.load(paths[1], allow_pickle=False) as data:
        selected = set(SHARED) | {'head_policy', 'fit_take', 'forecasts'}
        if str(data['head_policy']) == 'FULL':
            selected |= {'S_private', 'S_shared', 'H_private', 'H_shared'}
        head = {k: data[k].copy() for k in selected}
    with np.load(paths[2], allow_pickle=False) as data:
        v = data['v'].copy()
        np.testing.assert_array_equal(data['Y'], y)
    for name in ('names', 's'):
        np.testing.assert_array_equal(quote[name], names if name == 'names' else s)
    for number, name in enumerate(('C840', 'H840', 'S840', 'K840')):
        np.testing.assert_array_equal(head['forecasts'][number], forecasts[name])
    np.testing.assert_array_equal(head['query_LJ'], forecasts['L_J'])
    for path, row in zip(paths, (process, head_record, native_record)):
        checked(path, row, key)
    return quote, head, y, v
