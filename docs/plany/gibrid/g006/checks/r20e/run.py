import json,subprocess,hashlib
from pathlib import Path
from core import COMMIT,evaluate
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[5];D=HERE.parent/'r20d'
def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,stderr=subprocess.DEVNULL)
def save(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def metadata(commit,path):
    raw=git('ls-tree','-z',commit,'--',path)
    if not raw:return None
    if raw.count(b'\0')!=1:raise RuntimeError('tree_metadata')
    left,p=raw.rstrip(b'\0').split(b'\t');mode,kind,oid=left.split(b' ')
    if p!=path.encode():raise RuntimeError('tree_path')
    if mode not in (b'100644',b'100755') or kind!=b'blob':return mode.decode('ascii'),kind.decode('ascii'),0
    size=int(git('cat-file','-s',commit+':'+path))
    return mode.decode('ascii'),kind.decode('ascii'),size

def open_stream(commit,path):
    p=subprocess.Popen(['git','cat-file','blob',commit+':'+path],cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
    def finish(abort):
        if abort:p.kill()
        p.stdout.close();return p.wait()
    return p.stdout.read,finish

def main():
    assert (HERE/'SYNTHETIC_PASS.json').exists()
    assert not (HERE/'FREEZE.json').exists()
    assert git('branch','--show-current')==b'gl3-v-gibrid\n'
    assert git('cat-file','-t',COMMIT)==b'commit\n'
    subprocess.run(['git','merge-base','--is-ancestor',COMMIT,'gl3-v-gibrid'],cwd=REPO,check=True)
    lock=json.loads((D/'FROZEN.json').read_bytes())
    for n,h in lock.items():assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h
    refs=json.loads((D/'R20_D_REFERENCES.json').read_bytes());ids=json.loads((D/'R20_D_IDENTIFIERS.json').read_bytes())
    rr,ii=evaluate(refs,ids,metadata,open_stream)
    failures=[r for r in rr if r['status']!='verified_document_version']
    if failures:save('FIRST_MISMATCH.json',failures[0])
    save('R20_E_REFERENCES.json',rr);save('R20_E_IDENTIFIERS.json',ii)
    p=dict(status='PASS_DOCUMENT_SHA' if not failures else 'DOCUMENT_VERSION_GAPS',references=len(rr),identifiers=len(ii),
        verified=sum(r['status']=='verified_document_version' for r in rr),unknown=len(failures),
        commit=COMMIT,source='own_frozen_D',text_decoded=False,document_bytes_saved=False,section_whitelist=[],
        author_outputs_read=False,new_forecasts=0,new_losses=0,
        no_recorded_amendment=sum(i['amendment_status']=='no_recorded_amendment' for i in ii))
    save('R20_E_PROTOCOL.json',p)
    names=['R20_E_REFERENCES.json','R20_E_IDENTIFIERS.json','R20_E_PROTOCOL.json']
    save('FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}))
    print(json.dumps(p,ensure_ascii=False))
if __name__=='__main__':main()
