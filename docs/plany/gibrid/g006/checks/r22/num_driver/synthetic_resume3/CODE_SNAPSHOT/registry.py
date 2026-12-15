"""Pinned old own objects, with explicit integrity versus reproduction scopes."""
from pathlib import Path
import gzip
import hashlib
import json
from bootstrap import Stop,R22


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with gzip.open(path,'rt') as stream:
        return [json.loads(line) for line in stream]


class Registry:
    def __init__(self,objects,old_root,branches,blocks):
        self.root=Path(old_root);self.certificates={};self.stream_sha={}
        self.static={};self.missing={};self.emitted=set()
        first={branch:next(b for br,b in blocks if br==branch) for branch in branches}
        for obj in objects:
            kind,key=obj['kind'],tuple(obj['key'])
            if kind=='certificate':
                if key in self.certificates:
                    raise Stop('duplicate fixed old certificate key')
                self.certificates[key]=obj['old_sha256']
            elif kind in ['score','coefficient']:
                if obj['old_sha256'] is not None:
                    raise Stop('unanticipated signed old individual coefficient/score')
                self.missing.setdefault(key[:2],[]).append(obj)
            elif kind=='old_file':
                name=key[0];relative=Path(name)
                if relative.is_absolute() or '..' in relative.parts or sha(self.root/relative)!=obj['old_sha256']:
                    raise Stop('old input artifact integrity differs')
                branch=relative.parts[0] if relative.parts[0] in branches else branches[0]
                block=first[branch]
                if name.endswith('.jsonl.gz'):
                    block=relative.name.split('_')[-1][:-9]
                    if (branch,block) not in blocks:
                        raise Stop('unregistered old stream block')
                    self.stream_sha[(branch,block,relative.name)]=obj['old_sha256']
                self.static.setdefault((branch,block),[]).append(dict(key=['input_artifact',name],
                    original_sha256=obj['old_sha256'],reproduced_sha256=obj['old_sha256'],
                    status='ORIGINAL_ARTIFACT_INTEGRITY_VERIFIED_NOT_RECREATED'))
            else:
                raise Stop('unknown fixed old object purpose')

    def context(self,branch,block):
        context=(branch,block)
        if context in self.emitted:
            return []
        self.emitted.add(context)
        output=list(self.static.get(context,[]))
        for obj in self.missing.get(context,[]):
            if obj['kind']=='coefficient':
                output.append(dict(key=['coefficient']+obj['key'],original_sha256=None,
                    reproduced_sha256=None,status=obj['status']))
        return [dict(row,branch=branch,block=block) for row in output]

    def certificate(self,key,value_sha):
        if key not in self.certificates or self.certificates[key]!=value_sha:
            raise Stop('old full internal certificate SHA differs')
        branch,block=key[:2]
        return [dict(key=['certificate']+list(key),branch=branch,block=block,
                    original_sha256=value_sha,reproduced_sha256=value_sha,status='OLD_CERTIFICATE_REPRODUCED'),
                dict(key=['score']+list(key),branch=branch,block=block,
                    original_sha256=None,reproduced_sha256=None,status='NO_INDIVIDUAL_SHA_STORED')]

    def closed_streams(self,branch,block,new_root):
        output=[]
        for (br,b,name),expected in self.stream_sha.items():
            if (br,b)!=(branch,block):
                continue
            actual=sha(Path(new_root)/name)
            if actual!=expected:
                raise Stop('old pure stream bytes not reproduced: '+name)
            output.append(dict(branch=branch,block=block,key=['reproduced_stream',br,name],
                original_sha256=expected,reproduced_sha256=actual,status='PURE_STREAM_REPRODUCED'))
        return output


def synthetic(root,branch,block_list):
    root=Path(root);objects=[]
    for path in sorted(root.iterdir()):
        if path.is_file():
            objects.append(dict(kind='old_file',key=[branch+'/'+path.name],old_sha256=sha(path),status='STORED'))
    for block,cut,stop in block_list:
        suffix=f'_{branch}_{block}.jsonl.gz'
        for row in rows(root/('geometry'+suffix)):
            key=[branch,block,row['s'],row['policy']]
            objects.append(dict(kind='certificate',key=key,old_sha256=row['sha256']))
            objects.append(dict(kind='score',key=key,old_sha256=None,status='NO_INDIVIDUAL_SHA_STORED'))
        for row in rows(root/('parameters'+suffix)):
            for model in ['coarse','S','M','F']:
                obj=row['coarse'] if model=='coarse' else row['loadings']
                for precision in obj['precisions'] or [None]:
                    objects.append(dict(kind='coefficient',key=[branch,block,cut.isoformat(),row['ticker'],model,precision],
                        old_sha256=None,status='NO_INDIVIDUAL_SHA_STORED'))
    # Present the same branch-relative file scheme as real own S.
    registry_root=root.parent
    return objects,Registry(objects,registry_root,[branch],[(branch,b) for b,_,_ in block_list])


def historical(plan):
    inventory=R22/'num_prep/own_inventory1'
    if sha(inventory/'FREEZE.json')!=plan['own_registry_freeze_sha256']:
        raise Stop('old registry seal differs')
    for name,value in json.loads((inventory/'FREEZE.json').read_text())['files'].items():
        if sha(inventory/name)!=value:
            raise Stop('old registry artifact differs')
    objects=rows(inventory/'OBJECTS.jsonl.gz')
    blocks=[(r['branch'],r['block']) for r in plan['official_blocks']]
    return objects,Registry(objects,R22/'historical_S_run1',['E2016','E2018'],blocks)
