"""Deterministic diagnostic serialization and cross-h event registry, no readers."""
from datetime import date
import json
import math
import numpy as np
from .losses import episode_registry


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.dtype.kind == 'M':
            return plain(np.datetime_as_string(value).tolist())
        return plain(value.tolist())
    if isinstance(value, np.datetime64):
        return str(value)
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return dict(type='NONFINITE_SOURCE_METADATA', kind='NaN' if math.isnan(value) else str(value))
    return value


def canonical(value):
    return (json.dumps(plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def combine(results):
    """Never add horizon-specific gains/replication counts across horizons."""
    transfers, concentrations, registries = [], [], {}
    for key, result in sorted(results.items()):
        for contrast, row in result['contrasts'].items():
            transfers.extend(row['transfer_rows'])
            concentrations.append(dict(key=key, contrast=contrast, groups=row['concentration']))
            registries.setdefault(contrast, []).extend(row['event_records'])
    return dict(blocks=len(results), transfer=transfers, concentration=concentrations,
        target_episodes={contrast: episode_registry(rows) for contrast, rows in sorted(registries.items())},
        cross_h_loss_pooled=False, cross_h_independence_claimed=False, fits=0,
        new_forecasts=0, source_model_admission=False, final_admission=False)


def store(path, payload, check):
    raw = canonical(payload)
    if check:
        if path.read_bytes() != raw:
            raise ValueError('A1_DEEP_READONLY_REPLAY_DIFFERS:'+path.name)
    else:
        with path.open('xb') as stream:
            stream.write(raw)
    from hashlib import sha256
    return sha256(raw).hexdigest()
