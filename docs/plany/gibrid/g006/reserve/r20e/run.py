"""Pinned D metadata -> Git blobs directly to opaque hashing subprocess only."""
from pathlib import Path
from collections import Counter
import csv,hashlib,io,json,subprocess,sys
from core import COMMIT,Stop,scope,tree,verdict,identifier_results

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
D=HERE.parent/'r20d'


def sha(data):return hashlib.sha256(data).hexdigest()


def git(*args):
    r=subprocess.run(['git',*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if r.returncode:raise Stop('GitMetadataFailure')
    return r.stdout


def write_json(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,indent=2)


def write_csv(name,rows):
    with (HERE/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=tuple(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def frozen_D():
    freeze=json.loads((D/'FREEZE.json').read_text())
    if freeze['status']!='FROZEN_BEFORE_COMPARISON':raise Stop('DFreeze')
    selected={}
    for name in ('R20_D_IDENTIFIERS.csv','R20_D_REFERENCES.csv','R20_D_PROTOCOL.json'):
        path=D/name
        if path.is_symlink():raise Stop('DLink')
        data=path.read_bytes()
        if sha(data)!=freeze['files'][name]:raise Stop('DFrozenSHA')
        selected[name]=data
    protocol=json.loads(selected['R20_D_PROTOCOL.json'])
    if protocol['commit_R0']!=COMMIT or protocol['document_blobs_read']!=0:raise Stop('DProtocol')
    refs=list(csv.DictReader(io.StringIO(selected['R20_D_REFERENCES.csv'].decode(),newline='')))
    ids=list(csv.DictReader(io.StringIO(selected['R20_D_IDENTIFIERS.csv'].decode(),newline='')))
    scope(refs,ids)
    return refs,ids


def hash_blob(oid,size,expected):
    producer=subprocess.Popen(['git','cat-file','blob',oid],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    worker=subprocess.Popen([sys.executable,'-B',str(HERE/'hasher.py')],cwd=HERE,
                            stdin=producer.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    producer.stdout.close();out,err=worker.communicate();code=producer.wait()
    result=None
    if not worker.returncode and not err:
        try:result=json.loads(out)
        except Exception:pass
    status=verdict(expected,result,size,code,worker.returncode or bool(err))
    actual=result.get('sha256','') if isinstance(result,dict) else ''
    count=result.get('bytes_read','') if isinstance(result,dict) else ''
    return status,actual,count


def main():
    if json.loads((HERE/'SYNTHETIC_PASS.json').read_text()).get('status')!='PASS':raise Stop('SyntheticGate')
    if (HERE/'FREEZE.json').exists() or (HERE/'DOC_HASHES.csv').exists():raise Stop('ExistingResult')
    if git('branch','--show-current')!=b'gl3-v-gibrid\n':raise Stop('Branch')
    if Path(git('rev-parse','--show-toplevel').decode().strip()).resolve()!=ROOT:raise Stop('Workspace')
    write_json('INITIAL_PROTOCOL.json',dict(stage='E',permission='3c0adacea',D_pass='4b965ed2d',
              commit_R0=COMMIT,mode='opaque blob -> isolated SHA256 only'))
    refs,ids=frozen_D()
    if git('cat-file','-t',COMMIT)!=b'commit\n':raise Stop('CommitType')
    git('merge-base','--is-ancestor',COMMIT,'HEAD')
    prepared=[]
    for r in refs:
        oid=tree(git('ls-tree','--full-tree','-z',COMMIT,'--',r['path']),r['path'])
        size=None
        if oid is not None:
            raw=git('cat-file','-s',oid)
            if not raw.strip().isdigit():raise Stop('BlobSize')
            size=int(raw)
        prepared.append((r,oid,size))
    results=[]
    for r,oid,size in prepared:
        if oid is None:status,actual,count='unknown_missing_object','',''
        else:status,actual,count=hash_blob(oid,size,r['expected_sha256'])
        out=dict(reference_id=r['reference_id'],path=r['path'],commit=COMMIT,
                 expected_sha256=r['expected_sha256'],actual_sha256=actual,
                 expected_bytes='' if size is None else size,bytes_read=count,status=status)
        results.append(out)
        if status!='verified_sha256' and not (HERE/'FIRST_MISMATCH.json').exists():
            write_json('FIRST_MISMATCH.json',out)
    id_results=identifier_results(ids,{r['reference_id']:r for r in results})
    write_csv('DOC_HASHES.csv',results);write_csv('IDENTIFIERS.csv',id_results)
    protocol=dict(status='OWN_E_HASH_RESULTS_FROZEN',commit_R0=COMMIT,references=len(results),
                  reference_statuses=dict(Counter(r['status'] for r in results)),identifiers=len(id_results),
                  identifier_statuses=dict(Counter(r['version_status'] for r in id_results)),
                  document_text_decoded=False,document_bytes_saved=False,document_payload_printed=False,
                  semantic_document_reading=False,section_whitelist=[],forecast_openings=0,loss_openings=0)
    write_json('PROTOCOL.json',protocol)
    names=['DOC_HASHES.csv','IDENTIFIERS.csv','PROTOCOL.json','INITIAL_PROTOCOL.json',
           'SYNTHETIC_PASS.json','hasher.py','core.py','run.py','test_hashes.py']
    if (HERE/'FIRST_MISMATCH.json').exists():names.append('FIRST_MISMATCH.json')
    write_json('FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',files={n:sha((HERE/n).read_bytes()) for n in names}))
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as e:
        kind=str(e) if isinstance(e,Stop) else 'TechnicalError'
        write_json('INITIAL_FAILURE.json',dict(error_class=kind))
        print(kind);sys.exit(1)
