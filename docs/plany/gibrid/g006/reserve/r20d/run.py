"""R20-D: six-field inventory projection, then Git tree metadata only."""
from pathlib import Path
from collections import Counter
import hashlib,json,os,re,stat,subprocess,sys
from projector import FIELDS,Stop,line
from metadata import COMMIT,P_SHA,parse_projection,make_lock,valid_path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
SOURCE='docs/plany/gibrid/g006/reserve/inventory.csv'


def sha(data):return hashlib.sha256(data).hexdigest()


def git(*args):
    r=subprocess.run(['git',*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if r.returncode:raise Stop('GitMetadataError')
    return r.stdout


def parse_tree(data,path):
    if not data:return dict(presence='absent_in_pinned_commit',mode='')
    entries=data.split(b'\0')
    if len(entries)!=2 or entries[1]:raise Stop('TreeEntryCount')
    parts=entries[0].split(b'\t')
    if len(parts)!=2 or parts[1]!=path.encode():raise Stop('TreePath')
    fields=parts[0].split(b' ')
    if len(fields)!=3 or re.fullmatch(b'[0-9a-f]{40}',fields[2]) is None:raise Stop('TreeObject')
    mode,kind,oid=fields
    regular=mode in (b'100644',b'100755') and kind==b'blob'
    return dict(presence='ordinary_file' if regular else 'prohibited_nonregular_object',
                mode=mode.decode('ascii'),object_id=oid.decode('ascii'))


def document_metadata(path):
    if not valid_path(path):raise Stop('ProhibitedDocumentLookup')
    return parse_tree(git('ls-tree','--full-tree','-z',COMMIT,'--',path),path)


def json_file(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False)


def csv_file(name,fields,rows):
    with (HERE/name).open('xb') as f:
        f.write(line(fields))
        for r in rows:f.write(line(r[k] for k in fields))


def own_roster():
    source=HERE.parent/'r20p/ROSTER.csv'
    fd=os.open(str(source),os.O_RDONLY|os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):raise Stop('RosterNotRegular')
        with os.fdopen(fd,'rb',closefd=False) as f:data=f.read()
    finally:os.close(fd)
    if sha(data)!=P_SHA:raise Stop('OwnRosterSeal')
    return data


def inventory_projection():
    if git('cat-file','-t',COMMIT)!=b'commit\n':raise Stop('NotCommit')
    git('merge-base','--is-ancestor',COMMIT,'HEAD')
    entry=parse_tree(git('ls-tree','--full-tree','-z',COMMIT,'--',SOURCE),SOURCE)
    if entry['presence']!='ordinary_file':raise Stop('InventoryNotOrdinary')
    producer=subprocess.Popen(['git','cat-file','blob',entry['object_id']],cwd=ROOT,
                              stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    consumer=subprocess.Popen([sys.executable,'-B',str(HERE/'projector.py')],cwd=HERE,
                              stdin=producer.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    producer.stdout.close();data,errors=consumer.communicate();code=producer.wait()
    if consumer.returncode:
        error=re.fullmatch(rb'([A-Za-z]+) record=([0-9]+)\n',errors)
        if error:raise Stop(error[1].decode(),int(error[2]))
        raise Stop('ProjectorTechnicalError')
    if code or errors:raise Stop('InventoryPipeError')
    return data


def main():
    if json.loads((HERE/'SYNTHETIC_PASS.json').read_text()).get('status')!='PASS':raise Stop('SyntheticGate')
    if git('branch','--show-current')!=b'gl3-v-gibrid\n':raise Stop('Branch')
    if Path(git('rev-parse','--show-toplevel').decode().strip()).resolve()!=ROOT:raise Stop('Workspace')
    if (HERE/'FREEZE.json').exists() or (HERE/'R20_D_SIX_FIELDS.csv').exists():raise Stop('ExistingResult')
    json_file('INITIAL_PROTOCOL.json',dict(stage='D',card_commit='bb2c31d5c',
              independent_P_pass='c5d46ea84',commit_R0=COMMIT,path=SOURCE,whitelist=list(FIELDS),
              documents='Git tree metadata only; no document blob interface'))
    expected=own_roster();data=inventory_projection()
    rows,duplicates=parse_projection(data,expected)
    identifiers,references,unknown=make_lock(rows,document_metadata)
    if len(identifiers)!=1053:raise Stop('IdentifierCoverage')
    with (HERE/'R20_D_SIX_FIELDS.csv').open('xb') as f:f.write(data)
    csv_file('R20_D_IDENTIFIERS.csv',tuple(identifiers[0]),identifiers)
    csv_file('R20_D_REFERENCES.csv',tuple(references[0]),references)
    csv_file('R20_D_UNKNOWN.csv',('reference_id','reason','conflict_status'),unknown)
    protocol=dict(status='OWN_D_METADATA_FROZEN',commit_R0=COMMIT,path=SOURCE,
                  whitelist=list(FIELDS),roster_sha256=P_SHA,six_field_projection_sha256=sha(data),
                  identifiers=len(identifiers),duplicate_pairs=duplicates,references=len(references),
                  unknown_references=len(unknown),reference_statuses=dict(Counter(r['reference_status'] for r in references)),
                  git_presence=dict(Counter(r['git_presence'] for r in references)),
                  conflicting_references=sum(r['conflict_status']!='none' for r in references),
                  document_blobs_read=0,actual_document_sha256_computed=0,
                  actual_sha256_status='not_read',section_whitelist=[],section_status='not_authorized',
                  forecast_openings=0,loss_openings=0,relationship_search=False,
                  scope='metadata only; not a document-content SHA check or semantic audit')
    json_file('R20_D_PROTOCOL.json',protocol)
    names=['R20_D_SIX_FIELDS.csv','R20_D_IDENTIFIERS.csv','R20_D_REFERENCES.csv',
           'R20_D_UNKNOWN.csv','R20_D_PROTOCOL.json','INITIAL_PROTOCOL.json','SYNTHETIC_PASS.json',
           'projector.py','metadata.py','run.py','test_projection.py','test_references.py']
    json_file('FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',
                               files={n:sha((HERE/n).read_bytes()) for n in names}))
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':
    try:main()
    except Stop as e:
        json_file('INITIAL_FAILURE.json',dict(error_class=e.kind,record=e.record))
        print(e.kind+' record='+str(e.record));sys.exit(1)
    except Exception:
        if not (HERE/'INITIAL_FAILURE.json').exists():
            json_file('INITIAL_FAILURE.json',dict(error_class='TechnicalError',record=0))
        print('TechnicalError record=0');sys.exit(1)
