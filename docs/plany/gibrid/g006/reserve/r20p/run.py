"""Authorized R20-P: pinned ordinary Git blob -> isolated two-field projector."""
from pathlib import Path
import hashlib,json,os,re,subprocess,sys
from projector import ProjectionError,HEADER
from roster import roster

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
SOURCE='docs/plany/gibrid/g006/reserve/inventory.csv'


def commit_type(value):
    if value!=b'commit\n':raise ProjectionError('NotCommit',0)


def ordinary_entry(value):
    entries=value.split(b'\0')
    if len(entries)!=2 or entries[1]:raise ProjectionError('TreeEntryCount',0)
    parts=entries[0].split(b'\t')
    if len(parts)!=2 or parts[1]!=SOURCE.encode():raise ProjectionError('TreePath',0)
    fields=parts[0].split(b' ')
    if len(fields)!=3 or fields[0] not in (b'100644',b'100755') or fields[1]!=b'blob':
        raise ProjectionError('NotOrdinaryGitFile',0)
    if re.fullmatch(b'[0-9a-f]{40}',fields[2]) is None:raise ProjectionError('ObjectIdentifier',0)
    return fields[2].decode('ascii'),fields[0].decode('ascii')


def git(*args):
    result=subprocess.run(['git',*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if result.returncode:raise ProjectionError('GitMetadataError',0)
    return result.stdout


def write_json(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False)


def main():
    gate=json.loads((HERE/'SYNTHETIC_PASS.json').read_text())
    if gate.get('status')!='PASS':raise ProjectionError('SyntheticGate',0)
    if git('branch','--show-current')!=b'gl3-v-gibrid\n':raise ProjectionError('Branch',0)
    if Path(git('rev-parse','--show-toplevel').decode().strip()).resolve()!=ROOT:
        raise ProjectionError('Workspace',0)
    if (HERE/'ROSTER.csv').exists() or (HERE/'PROJECTION_SEAL.json').exists():
        raise ProjectionError('ExistingProjection',0)
    write_json('INITIAL_PROTOCOL.json',dict(stage='P',permission='83a28f11d',commit_R0=COMMIT,
               path=SOURCE,whitelist=['n','pravilo'],mode='isolated streaming; no other semantic fields'))
    commit_type(git('cat-file','-t',COMMIT))
    oid,mode=ordinary_entry(git('ls-tree','--full-tree','-z',COMMIT,'--',SOURCE))
    producer=subprocess.Popen(['git','cat-file','blob',oid],cwd=ROOT,stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    consumer=subprocess.Popen([sys.executable,'-B',str(HERE/'projector.py')],cwd=HERE,
                              stdin=producer.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    producer.stdout.close()
    projected,errors=consumer.communicate();producer_code=producer.wait()
    if consumer.returncode:
        match=re.fullmatch(rb'([A-Za-z]+) record=([0-9]+)\n',errors)
        if match:raise ProjectionError(match[1].decode(),int(match[2]))
        raise ProjectionError('ProjectorTechnicalError',0)
    if producer_code or errors:raise ProjectionError('BlobPipeError',0)
    try:canonical,counts=roster(projected)
    except ProjectionError:
        with (HERE/'FAILED_ALLOWED_FIELDS.csv').open('xb') as f:f.write(projected)
        raise
    with (HERE/'ROSTER.csv').open('xb') as f:f.write(canonical)
    seal=dict(status='OWN_PROJECTION_FROZEN',commit_R0=COMMIT,path=SOURCE,
              source_object_type='ordinary Git blob',git_mode=mode,whitelist=['n','pravilo'],
              header_exact_match=True,projection_file='ROSTER.csv',
              projection_sha256=hashlib.sha256(canonical).hexdigest(),**counts,
              archive_content_hashes_computed=0,forecast_openings=0,loss_openings=0,
              other_fields='structural CSV handling only; not decoded,logged,stored or forwarded',
              scope='P only; document graphs and relationship search remain closed')
    write_json('PROJECTION_SEAL.json',seal)
    print(json.dumps(seal,indent=2))


if __name__=='__main__':
    try:main()
    except ProjectionError as e:
        write_json('INITIAL_FAILURE.json',dict(error_class=e.kind,record=e.record))
        print(e.kind+' record='+str(e.record));sys.exit(1)
    except Exception:
        if not (HERE/'INITIAL_FAILURE.json').exists():
            write_json('INITIAL_FAILURE.json',dict(error_class='TechnicalError',record=0))
        print('TechnicalError record=0');sys.exit(1)
