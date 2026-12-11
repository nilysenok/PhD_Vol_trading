"""Scientific snapshot IDs exclude implementation-specific solver evidence."""
import hashlib
import pandas as pd
from c104_artifacts import canonical


def scientific(model):
    if model is None:
        return None
    keys = ('kind', 'coefficients') if model['kind'] == 'ridge' else ('kind', 'f0', 'trees')
    return {key: model[key] for key in keys}


def snapshot_id(bundle):
    payload = {key: bundle[key] for key in ('name', 'fit_cutoff', 'group', 'parameter',
                                           'ablation', 'selected_ids')}
    payload['fit_cutoff'] = pd.Timestamp(payload['fit_cutoff']).isoformat()
    payload['models'] = {head: scientific(model) for head, model in bundle['models'].items()}
    return hashlib.sha256(canonical(payload).encode()).hexdigest()
