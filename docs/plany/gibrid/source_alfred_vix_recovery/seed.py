"""Byte-identical accepted-only seed, with separate immutable provenance linkage."""
from pathlib import Path
import json
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.storage import Ledger,atomic,dump
from .snapshot import load_plan,OLD,HERE,sha

def same_or_copy(source,destination):
    if destination.exists():C.require(sha(destination)==sha(source),'existing seed differs')
    else:atomic(destination,source.read_bytes())

def seed(root,plan=None,old=None,seal_sha=None):
    plan=plan if plan is not None else load_plan()
    old=Path(old) if old is not None else OLD
    root=Path(root);rows={C.key(r):r for r in C.load_plan()}
    source=Ledger(old);links=[]
    for key in plan['seed_accepted_keys']:
        row=rows[key];record=source.existing(row)
        C.require(record is not None and record['status_kind']=='ACCEPTED','seed must be accepted')
        entry=dict(key=key,original_mode=record['mode'],files={})
        for directory,suffix in [('results','json'),('intents','json'),('bodies','csv')]:
            rel=f'{directory}/{key}.{suffix}';src=old/rel;dst=root/rel
            same_or_copy(src,dst)
            entry['files'][rel]=dict(original_sha256=sha(src),seed_sha256=sha(dst),bytes=src.stat().st_size)
        links.append(entry)
    linkage=dict(old_seal_sha256=seal_sha or plan['old_seal_sha256'],seed_count=len(links),links=links,
        no_network_requests=True,source_model_admission=False,predictor_admission=False)
    path=root/'SEED_LINKAGE.json'
    if path.exists():C.require(json.loads(path.read_text())==linkage,'seed linkage changed')
    else:dump(path,linkage)
    resolution=dict(original_failure_key=plan['controlled_retry_key'],
        original_failure_result_sha256=plan['original_failure_result_sha256'],
        original_failure_preserved=True,permitted_retry_attempt=2,
        permitted_new_result='results/'+plan['controlled_retry_key']+'.json',source_model_admission=False)
    path=root/'RESOLUTION_AUTHORITY.json'
    if path.exists():C.require(json.loads(path.read_text())==resolution,'resolution authority changed')
    else:dump(path,resolution)
    ignore=root/'local_headers/.gitignore';ignore.parent.mkdir(parents=True,exist_ok=True)
    if not ignore.exists():ignore.write_text('*\n')
    return linkage
