"""Separate R18 evaluate permission, bound to the previously sealed forecasts."""
import json,gzip
from source18 import permit,HERE
from storage18 import checksum
from timeline import prepare_barrier
SEAL='ed8c8ca49d8ccb6dce68101455537369bdc3c3115786b8a3e8eee568605c908a'


def require():
    permit();p=HERE/'EVALUATE_PERMISSION.json'
    if not p.exists():raise PermissionError('separate evaluate signal required')
    token=json.loads(p.read_text())
    if token.get('stage')!='evaluate'or token.get('forecast_seal_sha256')!=SEAL or token.get('authorization_commit')!='11de10ab5':raise PermissionError('evaluate token')
    root=HERE/'own'
    if not(root/'LOCK.jsonl.gz').exists()or checksum(root/'FORECAST_SEAL.jsonl.gz')!=SEAL:raise PermissionError('own complete18 seal SHA')
    with gzip.open(root/'supports.jsonl.gz','rt')as f:support=[json.loads(line)for line in f]
    if not prepare_barrier(support)['admitted']:raise PermissionError('global18 prepare barrier')
    with gzip.open(root/'PREPARATION.jsonl.gz','rt')as f:previous=json.loads(next(f))
    if previous.get('admitted')is not True or previous.get('loss_attempts')!=0:raise PermissionError('sealed preparation')
    return token
