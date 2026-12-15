"""Restore a complete witness without any foreign code or external path."""
import gzip
import json
import re
from portable import digest
from bootstrap import Stop


def restore_geometry(root,manifest,row):
    if row.get('day_proof') is None:
        return row
    reference=row['day_proof']['rank_proof']
    if set(reference)!={'$rank_ref'} or not re.fullmatch('[0-9a-f]{64}',reference['$rank_ref']):
        raise Stop('invalid shared proof reference')
    path=root.parent/'objects'/(reference['$rank_ref']+'.json.gz')
    with gzip.open(path,'rt') as stream:
        obj=json.load(stream)
    if digest(obj)!=reference['$rank_ref'] or obj['branch']!=manifest['branch'] or obj['prefix_sha256']!=manifest['source_prefix_sha256']:
        raise Stop('shared proof scope/SHA differs')
    if obj['A_sha256']!=row['day_proof']['portable_A_sha256']:
        raise Stop('proof matrix differs')
    row['day_proof']['rank_proof']=obj['rank_proof']
    if digest(row['day_proof'])!=row['proof_sha256']:
        raise Stop('restored complete witness SHA differs')
    return row
