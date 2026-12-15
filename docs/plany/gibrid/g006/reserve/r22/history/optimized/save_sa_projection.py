"""Persist already compared S-A date projections; no numerical replay."""
from pathlib import Path
import gzip, hashlib, json
from compare_sa import BASE, PEER, sha, read, project
out=BASE/'S_A_DIRECT_02'/'projections'
assert not out.exists()
result=json.loads((out.parent/'RESULT.json').read_text())
assert result['status']=='PASS_COMMON_FIELDS_S_A'
out.mkdir()
manifest={}
for role in ('author','independent'):
    for branch,folder in [('E2016','own_S_E2016_04'),('E2018','own_S_E2018_03')]:
        root=BASE/folder
        blocks=json.loads((root/'block_seal.json').read_text())['blocks']
        target=out/f'{role}_{branch}.jsonl.gz'
        count=0
        with target.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
                for block in blocks:
                    name=f"issuance_{branch}_{block['block']}.jsonl.gz"
                    source=root/name if role=='author' else PEER/branch/name
                    digest=sha(source)
                    lock=(json.loads((root/'OWN_FINAL_FREEZE.json').read_text())['files'] if role=='author' else json.loads((PEER/'FROZEN_OWN.json').read_text())['files'])
                    assert digest==lock[name if role=='author' else str(Path(branch)/name)]
                    for row in read(source):
                        p=project(row,block['cut'],role)
                        p['input_sha256']=digest;p['implementation']=role
                        stream.write((json.dumps(p,sort_keys=True,separators=(',',':'))+'\n').encode())
                        count+=1
        manifest[target.name]={'sha256':sha(target),'rows':count}
assert sum(v['rows'] for v in manifest.values())==2*37264
(out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
