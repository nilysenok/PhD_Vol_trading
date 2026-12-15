"""Distinct explicit evaluation permission, tied to the full prepared seal."""
import gzip,json,re
from artifacts import sha
from status import preliminary

SEALED={'forecasts.csv.gz','codes.csv.gz','coefficients.csv.gz','frozen.csv.gz'}


def evaluation_gate(out,permission):
    if not isinstance(permission,str) or not re.fullmatch('[0-9a-f]{64}',permission):
        raise PermissionError('separate owner evaluation signal required')
    seal_path=out/'FORECAST_SEAL.json.gz'
    if sha(seal_path)!=permission:raise PermissionError('evaluation permission does not match own freeze')
    with gzip.open(seal_path,'rt') as f:seal=json.load(f)
    if set(seal)!=SEALED:raise ValueError('incomplete/noncanonical own forecast seal')
    if any(sha(out/name)!=value for name,value in seal.items()):raise ValueError('prepared forecast changed')
    with gzip.open(out/'PREPARATION.json.gz','rt') as f:prep=json.load(f)
    if not prep['admitted']:raise PermissionError('global barrier: zero losses for both branches')
    if len(prep['support'])!=18 or len(prep['prefix'])!=36:raise PermissionError('incomplete global preparation')
    admitted,details=preliminary(prep['support'])
    if not admitted or details!=prep['branches']:raise PermissionError('global preparation certificate mismatch')
    return prep,seal
