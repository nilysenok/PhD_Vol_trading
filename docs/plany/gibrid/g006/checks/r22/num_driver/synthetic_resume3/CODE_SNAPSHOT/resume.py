"""Resume only sealed own NUM blocks, under a fresh attempt identifier."""
from pathlib import Path
import json
from bootstrap import HERE,Stop,sha


def load(previous,driver_id,through=None):
    if previous is None:
        return {}
    root=Path(previous).resolve()
    if HERE not in root.parents:
        raise Stop('resume may reference own driver output only')
    command=json.loads((root/'COMMAND.json').read_text())
    if command['code_id']!=driver_id:
        raise Stop('driver code changed at resume')
    candidates={}
    refs=root/'RESUMED_BLOCKS.json'
    if refs.exists():
        for ref in json.loads(refs.read_text()):
            path=(HERE/ref['path']).resolve()
            if HERE not in path.parents or sha(path/'manifest.json')!=ref['manifest_sha256']:
                raise Stop('resumed predecessor reference differs')
            candidates[(ref['branch'],ref['block'])]=path/'manifest.json'
    for branch in ['E2016','E2018']:
        for path in sorted((root/'numeric'/branch).glob('*/manifest.json')):
            candidates[(branch,path.parent.name)]=path
    selected={}
    found=through is None
    for (branch,block),path in sorted(candidates.items()):
            value=json.loads(path.read_text())
            if value['driver_id']!=driver_id or value['branch']!=branch:
                raise Stop('sealed NUM block belongs to another code/branch')
            if value['block']!=path.parent.name:
                raise Stop('sealed block identity differs')
            if set(value['files'])!={k+'.jsonl.gz' for k in ['models','training','daily','certificates','geometry','provenance']}:
                raise Stop('incomplete sealed stream set')
            for name,digest in value['files'].items():
                if name not in {k+'.jsonl.gz' for k in ['models','training','daily','certificates','geometry','provenance']}:
                    raise Stop('unsafe resumed path')
                if sha(path.parent/name)!=digest:
                    raise Stop('resumed stream SHA differs')
            key=(branch,value['block']);selected[key]=path.parent
            if through==branch+':'+value['block']:
                found=True
                break
    if not found:
        raise Stop('requested resume boundary is not sealed')
    plan=json.loads((HERE/'PLAN.json').read_text())
    order=[(r['branch'],r['block']) for r in plan['official_blocks']]
    if list(selected)!=order[:len(selected)]:
        raise Stop('resume blocks are not a complete official prefix')
    return selected
