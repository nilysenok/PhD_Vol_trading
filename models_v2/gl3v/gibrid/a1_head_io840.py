"""HEAD-stage only DEV issued-anchor and strictly mature teacher readers."""
import json
import numpy as np
from .a1_native840 import NATIVE, NAMES, H
from .a1_head_guard840 import opaque


def anchors(native_manifest, tag):
    row = next(r for r in native_manifest['branches'] if r['branch'] == tag)
    path = NATIVE/(tag+'_civil_issues.jsonl')
    if opaque(path) != row['append_log_sha256']:
        raise ValueError('A1_HEAD_CIVIL_LEDGER_CHANGED')
    start = np.datetime64('2015-01-01', 'D')
    end = np.datetime64(row['endpoint'], 'D')
    dates = np.arange(start, end+np.timedelta64(1, 'D'))
    result = np.full((3, len(dates), 17), np.nan)
    seen = np.zeros_like(result, dtype=bool)
    with path.open('rb') as stream:
        for raw in stream:
            record = json.loads(raw)
            request = record['request']
            if request['branch'] != tag or request['h'] not in H or request['name'] not in NAMES:
                raise ValueError('A1_HEAD_CIVIL_REQUEST_DOMAIN')
            day = np.datetime64(request['origin'], 'D')
            if str(day) != request['origin'] or day < start or day > end or record['status'] != 'OK':
                raise ValueError('A1_HEAD_CIVIL_REQUEST_DATE')
            hi, d, i = H.index(request['h']), int((day-start).astype(int)), NAMES.index(request['name'])
            value = float.fromhex(record['denominator_hex'])
            if seen[hi, d, i] or not np.isfinite(value) or value <= 0:
                raise ValueError('A1_HEAD_CIVIL_DUPLICATE_OR_BAD_LJ')
            seen[hi, d, i], result[hi, d, i] = True, value
    if not seen.all():
        raise ValueError('A1_HEAD_CIVIL_DELIVERY_INCOMPLETE')
    return dates, result, row['append_log_sha256']


def mature_responses(arrays, take, native_records):
    tag, h, cut = str(arrays['tag']), int(arrays['h']), arrays['cut']
    hi = H.index(h)
    r, y, denominator = (np.empty(len(take)) for _ in range(3))
    keys = arrays['train_key'][take]
    if not (arrays['train_v'][take, 2] < cut).all():
        raise ValueError('A1_HEAD_IMMATURE_JOINT_LABEL')
    for key in sorted(set(keys)):
        branch, block, horizon = str(key).split('_')
        if branch != tag or 'Q' not in block or int(horizon) != h or key not in native_records:
            raise ValueError('A1_HEAD_FORBIDDEN_RESPONSE_SOURCE')
        source = native_records[key]
        path = NATIVE/source['file']
        if opaque(path) != source['sha256']:
            raise ValueError('A1_HEAD_NATIVE_CHANGED_AT_LABEL_READ')
        pos = np.flatnonzero(keys == key)
        rows = take[pos]
        d, i = arrays['train_row'][rows], arrays['train_i'][rows]
        with np.load(path, allow_pickle=False) as data:
            if int(data['h']) != h or str(data['tag']) != tag or str(data['block']) != block:
                raise ValueError('A1_HEAD_RESPONSE_HORIZON_CONTRACT')
            np.testing.assert_array_equal(data['s'][d], arrays['train_s'][rows])
            np.testing.assert_array_equal(data['v'][d, i], arrays['train_v'][rows, hi])
            np.testing.assert_array_equal(data['L_J'][d, i], arrays['train_LJ'][rows])
            if not data['mask19'][d, i].all() or not (arrays['train_v'][rows, 2] <= data['end']).all():
                raise ValueError('A1_HEAD_QUARTER_PURGE_OR_READY19')
            y[pos], denominator[pos] = data['Y'][d, i], data['L_J'][d, i]
    with np.errstate(over='raise', under='raise', invalid='raise', divide='raise'):
        r[:] = y/denominator
    if not (np.isfinite(r).all() and (r > 0).all() and np.isfinite(y).all() and (y > 0).all()):
        raise ValueError('A1_HEAD_INVALID_SELECTED_RESPONSE')
    return r, y, denominator
