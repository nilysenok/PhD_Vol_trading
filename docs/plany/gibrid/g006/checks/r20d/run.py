"""Pinned D execution: only inventory blob; document objects use ls-tree only."""
import os,subprocess,json,hashlib
from pathlib import Path
from projector import pairs,collect,canonical,ProjectionError
from metadata import COMMIT,build
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[5]
SOURCE='docs/plany/gibrid/g006/reserve/inventory.csv'
P_SHA='3b3c79e8725cc5d755aa3e378917217aa6c78c07cc5c47d6d8a648bd4b73d3a7'
def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,stderr=subprocess.DEVNULL)
def save(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def main():
    assert (HERE/'SYNTHETIC_PASS.json').exists()
    for n in ('FROZEN.json','PROJECTION.csv','STOP.json'):assert not (HERE/n).exists()
    assert git('branch','--show-current')==b'gl3-v-gibrid\n'
    assert git('cat-file','-t',COMMIT)==b'commit\n'
    assert git('rev-parse','--verify',COMMIT).decode().strip()==COMMIT
    subprocess.run(['git','merge-base','--is-ancestor',COMMIT,'gl3-v-gibrid'],cwd=REPO,check=True)
    from metadata import presence
    assert presence(git('ls-tree','-z',COMMIT,'--',SOURCE),SOURCE)=='ordinary_file'
    process=subprocess.Popen(['git','cat-file','blob',COMMIT+':'+SOURCE],cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
    try:rows,duplicates,records=collect(pairs(lambda:os.read(process.stdout.fileno(),1)))
    except ProjectionError as e:
        process.kill();process.wait();save('STOP.json',dict(kind=e.kind,record=e.record));raise SystemExit(1)
    assert process.wait()==0
    roster=canonical(rows,True)
    assert hashlib.sha256(roster).hexdigest()==P_SHA
    assert roster==(HERE.parent/'r20p/PROJECTION.csv').read_bytes()
    p=json.loads((HERE.parent/'r20p/RESULT.json').read_text())
    assert duplicates==p['duplicate_pairs'] and records==p['source_records']
    ids,refs=build(rows,lambda commit,path:git('ls-tree','-z',commit,'--',path))
    projection=canonical(rows)
    with (HERE/'PROJECTION.csv').open('xb') as f:f.write(projection)
    save('R20_D_IDENTIFIERS.json',ids);save('R20_D_REFERENCES.json',refs)
    protocol=dict(status='PASS_D_METADATA',records=records,unique_pairs=len(rows),duplicate_pairs=duplicates,
        roster_sha256=P_SHA,projection_sha256=hashlib.sha256(projection).hexdigest(),
        whitelist=['n','pravilo','card','card_sha256','amendment','amendment_sha256'],
        document_blobs_read=0,document_sha_checked=0,section_authorization=False,
        author_outputs_read=False,new_forecasts=0,new_losses=0,
        git_presence_counts={s:sum(r['git_presence']==s for r in refs) for s in sorted({r['git_presence'] for r in refs})},
        status_counts={s:sum(r['reference_status']==s for r in refs) for s in sorted({r['reference_status'] for r in refs})})
    save('R20_D_PROTOCOL.json',protocol)
    names=['PROJECTION.csv','R20_D_IDENTIFIERS.json','R20_D_REFERENCES.json','R20_D_PROTOCOL.json']
    save('FROZEN.json',{n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names})
    print(json.dumps(protocol,ensure_ascii=False))
if __name__=='__main__':main()
