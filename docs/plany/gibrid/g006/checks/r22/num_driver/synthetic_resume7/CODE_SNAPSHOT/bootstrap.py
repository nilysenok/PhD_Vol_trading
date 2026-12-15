"""Pinned own dependencies and a closed historical gate; no source access."""
from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
R22=HERE.parent
G006=R22.parents[1]


class Stop(RuntimeError):
    pass


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_prior():
    for folder,name,digest in [
        ('num','FROZEN_NUM_SYNTHETIC.json','5c99dc1b13b716496830fc719ca3edee78758eaa445d7a0bc281a991e95b546f'),
        ('num_prep','FROZEN_PREP.json','6c70e8b3a092c7bcb60fe9f24dae6728e4a0ecfbd4c86a81f7a829d2bbc628a6')]:
        root=R22/folder;seal=root/name
        if sha(seal)!=digest:
            raise Stop('prior own seal changed')
        for relative,value in json.loads(seal.read_text())['files'].items():
            p=Path(relative)
            if p.is_absolute() or '..' in p.parts or sha(root/p)!=value:
                raise Stop('prior own artifact differs')
    plan=json.loads((HERE/'PLAN.json').read_text())
    for name,value in plan['legacy_code_sha256'].items():
        if sha(R22/name)!=value:
            raise Stop('old own dependency changed')
    allowed={'checks/r22p/audit.py','checks/r22p/signatures.csv','reserve/R22_SOURCE_LOCK.json'}
    if set(plan['external_own_dependencies'])!=allowed:
        raise Stop('external own dependency set differs')
    for name,value in plan['external_own_dependencies'].items():
        if sha(G006/name)!=value:
            raise Stop('own source helper/signature dependency changed')
    if sha(R22/'num_prep/own_inventory1/FREEZE.json')!=plan['own_registry_freeze_sha256']:
        raise Stop('fixed old-object registry changed')
    sys.path[0:0]=[str(HERE),str(R22/'num'),str(R22/'num_prep'),str(R22)]
    return plan


def authorize_history(expected):
    auth_path=G006/'reserve/R22_NUM_HISTORY_AUTH.json'
    if not expected or not auth_path.exists():
        raise Stop('historical NUM execution is not authorized')
    if sha(auth_path)!=expected:
        raise Stop('historical authorization SHA differs')
    auth=json.loads(auth_path.read_text())
    if auth.get('scope')!='R22_NUM_S' or auth.get('history_allowed') is not True or auth.get('E_allowed') is not False:
        raise Stop('wrong authorization scope')
    seal=HERE/'FROZEN_DRIVER.json'
    if not seal.exists() or auth['driver_freeze_sha256']!=sha(seal):
        raise Stop('driver authorization does not bind frozen code')
    frozen=json.loads(seal.read_text())
    for name,value in frozen['code_sha256'].items():
        if sha(HERE/name)!=value:
            raise Stop('driver code changed after freeze')
    if sha(HERE/'PLAN.json')!=frozen['input_plan_sha256']:
        raise Stop('driver input plan changed after freeze')
    if auth['source_lock_sha256']!='518fbae549c73df4a6f3bc8a6ac9b4274f1dfb330406542a639415938f9d14db':
        raise Stop('source lock authorization differs')
    return auth
