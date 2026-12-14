"""Synthetic envelope tree; only fabricated metadata and generated book tables."""
from pathlib import Path
import json
from revision_market_check_reader import IDS,ALLOWED,digest,canonical


def put(repo,path,data,sha):
    p=repo/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);sha[path]=digest(data)


def build(repo,books):
    repo=Path(repo);pinned={}
    for n in (124,125,126,128):
        sha={};root=f'data/run/diap_c{n}_independent_01/selected';record=dict(role='independent',round='C'+str(n),label='синтетика');provenance=digest(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode());run='synthetic'+str(n)
        put(repo,root+'/provenance.json',canonical(dict(run_id=run,provenance=record,provenance_sha256=provenance)).encode(),sha)
        names=list(dict.fromkeys([f'C{n}:REF118-S5',f'C{n}:REF118-S6',*[name for name in IDS if name.startswith(f'C{n}:')]]));events=[]
        for k,name in enumerate(names):
            selected=IDS.index(name) if name in IDS else 0 if name.endswith('S5') else 1;artifacts={};strategy='S5' if name.endswith('S5') or ':S5-' in name else 'S6';folder='book'+str(k)
            for key in ALLOWED:
                frame=books[selected][key];payload=frame.to_parquet(index=False,compression='zstd');relative=folder+'/'+key+'.parquet'
                artifacts[key]=dict(path=relative,sha256=digest(payload),rows=len(frame),columns=list(frame),dtypes=[str(x) for x in frame.dtypes])
                if name in IDS:put(repo,root+'/'+relative,payload,sha)
            common=dict(run_id=run,provenance_sha256=provenance,name=name,strategy=strategy,attempt_id=str(k));manifest=dict(common,views={'primary':dict(metadata=dict(policy_id=name),artifacts=artifacts)})
            path=folder+'/manifest.json';data=canonical(manifest).encode();put(repo,root+'/'+path,data,sha)
            events.extend([dict(common,status='START'),dict(common,status='SUCCESS',manifest=path,manifest_sha256=digest(data))])
        journal=''.join(canonical(e)+'\n' for e in events).encode();put(repo,root+'/lifecycle.jsonl',journal,sha)
        prefix='docs/plany/diap/krugi/';p=prefix+f'c{n}_reference.py';source=('PINS='+repr({'author':('a'*64,'b'*64),'independent':('c'*64,'d'*64)})+'\nfor key in '+repr(('positions','dni','rate','trades','best5_selected','best5_ranking','best5_reduced_days'))+":\n    pd.testing.assert_frame_equal(before,after,check_exact=key=='positions',rtol=0.,atol=2e-12)\n").encode();put(repo,p,source,{})
        pinned[p]=source;p=prefix+f'c{n}_evidence.json';evidence=canonical(dict(audit=dict(status='PASS',reference=['PASS','PASS']),sha256=sha)).encode();put(repo,p,evidence,{});pinned[p]=evidence
    return pinned
