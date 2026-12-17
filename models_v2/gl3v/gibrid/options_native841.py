"""841 native/parent readers: feature whitelist only, no response decoding."""
import json
from pathlib import Path
import numpy as np
from .a1_input840 import ROOT
from .a1_native840 import NAMES, H
from .options_lineage841 import opaque
from . import options_kge841 as kge

FIELDS = ('names', 'train_s', 'train_v', 'train_i', 'train_z', 'train_pathvalid',
          'train_pathreason', 'train_LJ', 'query_s', 'query_z', 'query_LJ',
          'query_valid', 'query_pathreason', 'target_anchor')


def native(lineage, key):
    row = lineage['records'][key]
    path = ROOT/row['native835']['path']
    if opaque(path) != row['native835']['sha256']:
        raise ValueError('841_NATIVE835_BYTES_CHANGED')
    tag, block, h_text = key.split('_'); h = int(h_text)
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in FIELDS}
    if tuple(arrays['names']) != NAMES or str(arrays['target_anchor']) != f'L_J_h{h}':
        raise ValueError('841_NATIVE_UNIVERSE_OR_H_ANCHOR')
    q = row['legacy_private_active']
    if q['allowed_fields'] != ['active'] or opaque(ROOT/q['path']) != q['sha256']:
        raise ValueError('841_PRIVATE_ACTIVE_BYTES')
    with np.load(ROOT/q['path'], allow_pickle=False) as data:
        active = data['active'].copy()  # No r, beta, loss or current targets.
    if active.dtype != bool or active.shape != (17,):
        raise ValueError('841_PAST_ACTIVE_SCHEMA')
    parent = row['civil_native']
    if opaque(ROOT/parent['path']) != parent['sha256']:
        raise ValueError('841_OWN_NATIVE_BYTES')
    with np.load(ROOT/parent['path'], allow_pickle=False) as data:
        if int(data['h']) != h or str(data['tag']) != tag or str(data['block']) != block:
            raise ValueError('841_OWN_NATIVE_H_BRANCH')
        np.testing.assert_array_equal(data['s'], arrays['query_s'])
        np.testing.assert_array_equal(data['names'], arrays['names'])
        np.testing.assert_array_equal(data['L_J'], arrays['query_LJ'])
    arrays['legacy_active'] = active
    arrays['source_native_sha'] = np.array(row['native835']['sha256'])
    arrays['source_parent_sha'] = np.array(parent['sha256'])
    return arrays


def verify_frame_keys(frame, tag, provenance):
    records = sorted((str(row.date.date()), str(row.ticker))
                     for row in frame[['date', 'ticker']].itertuples(index=False))
    if len(set(records)) != len(records): raise ValueError('841_DUPLICATE_RAW_KEY')
    from hashlib import sha256
    raw = ''.join(d+','+name+'\n' for d, name in records).encode()
    expected = provenance['keys_prefixes'][tag]
    if len(records) != expected['rows'] or sha256(raw).hexdigest() != expected['keys_sha256']:
        raise ValueError('841_RAW_KEY_DOMAIN_MISMATCH')


def civil_kge(frame, archives, civil):
    first = archives[0]
    for other in archives[1:]:
        for field in ('names', 'train_s', 'train_v', 'train_i', 'train_z', 'train_pathvalid', 'query_s'):
            np.testing.assert_array_equal(other[field], first[field])
    value = kge.replay(frame, NAMES, first['train_s'], first['train_i'], first['train_z'], civil)
    at = civil.searchsorted(first['query_s'])
    np.testing.assert_array_equal(civil[at], first['query_s'])
    for current in archives:
        np.testing.assert_allclose(value['query_z'][at], current['query_z'], atol=1e-10, rtol=0.)
        np.testing.assert_array_equal(value['pathreason'][at], current['query_pathreason'])
        expected = value['pathvalid'][at] & value['raw_ok'][at] & current['legacy_active']
        np.testing.assert_array_equal(expected, current['query_valid'])
    return value, at


def own_anchors(tag, lineage):
    from .a1_head_io840 import anchors
    path = ROOT/'civil_provider_dev/data/manifest.json'
    expected = lineage['metadata_sha256']['civil_provider_dev/data/manifest.json']
    if opaque(path) != expected: raise ValueError('841_PARENT_MANIFEST_CHANGED')
    return anchors(json.loads(path.read_text()), tag)
