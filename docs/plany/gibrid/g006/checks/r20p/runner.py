"""Pinned Git ordinary blob -> isolated two-column projector -> frozen roster."""
from pathlib import Path
import subprocess,os,json,hashlib,re,sys
from projector import ProjectionError,pairs,collect,canonical
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[5]
COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
SOURCE='docs/plany/gibrid/g006/reserve/inventory.csv'


def metadata(commit_type,resolved,entry):
    if commit_type!=b'commit\n':raise ProjectionError('NotCommit',0)
    if resolved!=COMMIT.encode()+b'\n':raise ProjectionError('CommitMismatch',0)
    records=entry.split(b'\0')
    if len(records)!=2 or records[1]!=b'':raise ProjectionError('TreeEntryCount',0)
    try:
        prefix,path=records[0].split(b'\t');mode,kind,object_id=prefix.split(b' ')
    except ValueError:raise ProjectionError('TreeEntrySyntax',0)from None
    if path!=SOURCE.encode():raise ProjectionError('TreePathMismatch',0)
    if kind!=b'blob'or mode not in (b'100644',b'100755'):raise ProjectionError('NotOrdinaryGitFile',0)
    if not re.fullmatch(b'[0-9a-f]{40}',object_id):raise ProjectionError('GitObjectIdentity',0)
    # The opaque blob id is used only for structural verification and not exported.
    return mode.decode('ascii')


def git(*args):
    p=subprocess.run(['git',*args],cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if p.returncode:raise ProjectionError('GitMetadataCommand',0)
    return p.stdout


def main():
    ready=HERE/'SYNTHETIC_PASS.json'
    if not ready.exists()or json.loads(ready.read_text()).get('passed')is not True:raise ProjectionError('SyntheticNotPassed',0)
    if any((HERE/n).exists()for n in ('PROJECTION.csv','RESULT.json','FROZEN.json','STOP.json')):raise ProjectionError('ExistingProjectionAttempt',0)
    mode=metadata(git('cat-file','-t',COMMIT),git('rev-parse','--verify',COMMIT),git('ls-tree','-z',COMMIT,'--',SOURCE))
    child=subprocess.Popen(['git','cat-file','blob',COMMIT+':'+SOURCE],cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
    try:
        unique,duplicates,records=collect(pairs(lambda:os.read(child.stdout.fileno(),1)),True)
        child.stdout.close()
        if child.wait()!=0:raise ProjectionError('GitBlobCommand',0)
    except BaseException:
        child.stdout.close()
        if child.poll()is None:child.kill()
        child.wait();raise
    payload=canonical(unique);digest=hashlib.sha256(payload).hexdigest()
    result=dict(status='PASS_P_ROSTER_ONLY',commit_R0=COMMIT,path=SOURCE,commit_type='commit',git_mode=mode,git_object_type='blob',
        header_matches_H=True,whitelist=['n','pravilo'],positions_zero_based=[0,1],
        source_records=records,unique_pairs=len(unique),duplicate_pairs=duplicates,all_n_150_500=True,three_names_each=True,
        order='stable first occurrence of exact pair; ordinal from0',name_normalization='none',encoding='UTF-8 LF minimal CSV quoting',
        projection_sha256=digest,projection='PROJECTION.csv',unselected_semantic_fields=0,
        new_forecasts=0,new_losses=0,relationship_search=False,document_audit=False,author_outputs_read_before_freeze=False)
    with(HERE/'PROJECTION.csv').open('xb')as f:f.write(payload)
    with(HERE/'RESULT.json').open('x')as f:json.dump(result,f,ensure_ascii=False,indent=2)
    with(HERE/'FROZEN.json').open('x')as f:json.dump(dict(stage='own_projection_frozen_before_comparison',projection_sha256=digest,commit_R0=COMMIT,unique_pairs=len(unique),duplicate_pairs=duplicates),f,indent=2)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    try:main()
    except ProjectionError as e:
        item=dict(status='STOP',error_class=e.kind,record=e.record)
        if not(HERE/'STOP.json').exists():
            with(HERE/'STOP.json').open('x')as f:json.dump(item,f)
        print(json.dumps(item));sys.exit(1)
    except Exception as e:
        item=dict(status='STOP',error_class=type(e).__name__,record=0)
        if not(HERE/'STOP.json').exists():
            with(HERE/'STOP.json').open('x')as f:json.dump(item,f)
        print(json.dumps(item));sys.exit(1)
