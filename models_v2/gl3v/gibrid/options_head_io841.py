"""HEAD841 feature packet decode, selected mature native label join and exports."""
from pathlib import Path
import json
import numpy as np
from .a1_input840 import ROOT
from .a1_native840 import NAMES, H
from .options_lineage841 import opaque

FIELDS = {'tag','block','h','names','cut','end','s','civil_s','query_civil_index','train_key','train_row',
    'train_s','train_v','train_i','train_z','train_LJ','train_pathvalid','query_z','civil_z',
    'query_LJ','civil_LJ','query_legacy_valid','civil_legacy_valid','query_pathvalid','civil_pathvalid',
    'query_C','query_level','query_u','civil_C','civil_level','civil_u','active','counts','updates','shapes',
    'selected','take','policy','rank','potential','XA','Xq','source_u','full_spectrum','reference','tau',
    'nuisance_A','residual_level','nuisance_L','residual_shape','preconditioner_cholesky',
    'query_common_ready','query_joint_ready','query_potential_counts','civil_common_ready','civil_joint_ready',
    'civil_potential_counts','source_native_sha','source_parent_sha','source_private_active_sha',
    'source_api_grant_sha','source_lineage_sha','source_ledger_sha','parameter_sha'}

GEOMETRY = {'origins','origin_weight_num','origin_weight_den','take','weights','weight_num','weight_den',
    'D','means','c_mean','knots','knots_valid','basis_mean','G','JB','M'}
SOURCE = {'known','coordinates','c','ratio','date','status','coverage','selected_dates','reasons','snapshot_versions','raw_sha'}
FIELDS |= {'geometry_'+k for k in GEOMETRY} | {p+'_source_'+k for p in ('train','query','civil') for k in SOURCE}

def load(path, expected, key):
    if opaque(path) != expected: raise ValueError('841_HEAD_INPUT_CHANGED')
    with np.load(path, allow_pickle=False) as data:
        fields = [k for k in data.files if k in FIELDS]
        if set(fields) != set(data.files): raise ValueError('841_HEAD_INPUT_FIELD_NOT_ALLOWED')
        arrays = {k: data[k].copy() for k in fields}
    if tuple(arrays['names']) != NAMES or key != f"{str(arrays['tag'])}_{str(arrays['block'])}_{int(arrays['h'])}":
        raise ValueError('841_HEAD_INPUT_IDENTITY')
    if int(arrays['h']) not in H or str(arrays['tag']) not in ('full','T2019'):
        raise ValueError('841_HEAD_INPUT_SCOPE')
    return arrays


def specification(arrays):
    result = {k:arrays[k] for k in ('policy','active','rank','take')}
    if str(arrays['policy']) != 'COLD_LJ':
        result.update({k:arrays[k] for k in ('XA','Xq','source_u')})
        result['geometry'] = {k.removeprefix('geometry_'):v for k,v in arrays.items() if k.startswith('geometry_')}
    return result


def responses(arrays, take, lineage):
    tag, h, cut = str(arrays['tag']), int(arrays['h']), arrays['cut']; hi = H.index(h)
    take = np.asarray(take, int)
    s, v, index = arrays['train_s'][take], arrays['train_v'][take], arrays['train_i'][take]
    if not ((s < v[:,0]) & (v[:,0] < v[:,1]) & (v[:,1] < v[:,2]) & (v[:,2] < cut)).all():
        raise ValueError('841_HEAD_SELECTED_IMMATURE_TRIPLE')
    y, lj = np.empty(len(take)), np.empty(len(take))
    keys = arrays['train_key'][take]
    for key in sorted(set(keys)):
        branch, block, hh = str(key).split('_')
        if branch != tag or 'Q' not in block or int(hh) != h:
            raise ValueError('841_HEAD_ONLY_PAST_WARM_RESPONSE')
        record = lineage['records'][key]['civil_native']; path = ROOT/record['path']
        if opaque(path) != record['sha256']: raise ValueError('841_HEAD_NATIVE_RESPONSE_CHANGED')
        at = np.flatnonzero(keys == key); rows = take[at]; d = arrays['train_row'][rows]; i = index[at]
        with np.load(path, allow_pickle=False) as data:
            if tuple(data['names']) != NAMES or str(data['tag']) != tag or str(data['block']) != block or int(data['h']) != h:
                raise ValueError('841_HEAD_NATIVE_H_BRANCH')
            np.testing.assert_array_equal(data['s'][d], s[at])
            np.testing.assert_array_equal(data['v'][d,i], v[at,hi])
            np.testing.assert_array_equal(data['L_J'][d,i], arrays['train_LJ'][rows])
            if not data['mask19'][d,i].all() or not (v[at,2] <= data['end']).all() or not (data['end'] < cut):
                raise ValueError('841_HEAD_NATIVE_READY19_OR_QUARTER_PURGE')
            y[at], lj[at] = data['Y'][d,i], data['L_J'][d,i]
    if not (np.isfinite(y).all() and np.isfinite(lj).all()) or (y <= 0).any() or (lj <= 0).any():
        raise ValueError('841_HEAD_POSITIVE_SELECTED_Y_LJ')
    return {'Y':y, 'LJ':lj}  # Canonical Decimal40 quotient belongs to the original core.


def serialized(fitted):
    def plain(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        raise TypeError(type(value).__name__)
    out = {'head_policy':np.array(fitted['policy'])}
    for rule in ('A','L','S'):
        out['fitted_'+rule] = np.array(fitted['fitted'][rule])
        if not fitted['fitted'][rule]: continue
        for key, value in fitted['parameters'][rule].items():
            if key == 'certificate':
                out[rule+'_certificate_json'] = np.array(json.dumps(value,default=plain,sort_keys=True,separators=(',',':'),allow_nan=False))
            else: out[rule+'_'+key] = value
    return out
