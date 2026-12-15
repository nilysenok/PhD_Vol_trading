"""Own verified E binding -> isolated worker -> numeric structural metadata only."""
from pathlib import Path
import csv,hashlib,io,json,re,subprocess,sys
from worker import WORDS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
E=HERE.parent/'r20e'
COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
PATH=re.compile(r'docs/plany/gibrid/kartochki/K[0-9][A-Za-z0-9_.-]*\.md\Z')
HEX=re.compile(r'[0-9a-f]{64}\Z')


class Stop(Exception):pass


def sha(data):return hashlib.sha256(data).hexdigest()


def git(*args):
    r=subprocess.run(['git',*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if r.returncode:raise Stop('GitMetadataFailure')
    return r.stdout


def json_file(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,indent=2)


def csv_file(name,fields,rows):
    with (HERE/name).open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(fields);w.writerows(rows)


def frozen_E():
    freeze=json.loads((E/'FREEZE.json').read_text());data={}
    if freeze['status']!='FROZEN_BEFORE_COMPARISON':raise Stop('EFreeze')
    for name in ('DOC_HASHES.csv','IDENTIFIERS.csv','PROTOCOL.json'):
        path=E/name
        if path.is_symlink():raise Stop('ELink')
        value=path.read_bytes()
        if sha(value)!=freeze['files'][name]:raise Stop('FrozenESHA')
        data[name]=value
    protocol=json.loads(data['PROTOCOL.json'])
    if protocol['commit_R0']!=COMMIT or protocol['semantic_document_reading']:raise Stop('EProtocol')
    refs=list(csv.DictReader(io.StringIO(data['DOC_HASHES.csv'].decode(),newline='')))
    ids=list(csv.DictReader(io.StringIO(data['IDENTIFIERS.csv'].decode(),newline='')))
    if len(refs)!=122 or len(ids)!=1053:raise Stop('ScopeCoverage')
    keys=set();paths=set()
    for r in refs:
        if r['reference_id'] in keys or r['path'] in paths:raise Stop('DuplicateBinding')
        keys.add(r['reference_id']);paths.add(r['path'])
        if r['commit']!=COMMIT or PATH.fullmatch(r['path']) is None or '..' in r['path']:raise Stop('OutsideScope')
        if r['status']!='verified_sha256' or r['actual_sha256']!=r['expected_sha256']:raise Stop('UnverifiedDocument')
        if HEX.fullmatch(r['actual_sha256']) is None:raise Stop('SHAFormat')
    for i,r in enumerate(ids):
        if int(r['ordinal'])!=i or r['card_reference_id'] not in keys:raise Stop('IdentifierBinding')
        if r['amendment_reference_id']!='none' and r['amendment_reference_id'] not in keys:raise Stop('IdentifierBinding')
    return refs,ids


def blob(path):
    data=git('ls-tree','--full-tree','-z',COMMIT,'--',path).split(b'\0')
    if len(data)!=2 or data[1]:raise Stop('TreeMultiplicity')
    parts=data[0].split(b'\t')
    if len(parts)!=2 or parts[1]!=path.encode():raise Stop('TreeSubstitution')
    entry=parts[0].split(b' ')
    if len(entry)!=3 or entry[0] not in (b'100644',b'100755') or entry[1]!=b'blob':raise Stop('NotOrdinary')
    return entry[2].decode('ascii')


def validate(value,expected,size):
    if set(value)!=set(('sha256','bytes','lines','elements','mask_or')):raise Stop('WorkerSchema')
    if value['sha256']!=expected or value['bytes']!=size:raise Stop('WorkerIdentity')
    last=0;combined=0
    for i,row in enumerate(value['lines'],1):
        if len(row)!=5:raise Stop('LineSchema')
        n,start,end,digest,mask=row
        if any(type(x) is not int for x in (n,start,end,mask)):raise Stop('LineType')
        if n!=i or start!=last or not start<end<=size or HEX.fullmatch(digest) is None:raise Stop('LineBounds')
        if not 0<=mask<(1<<len(WORDS)):raise Stop('MaskBounds')
        last=end;combined|=mask
    if last!=size or value['mask_or']!=combined:raise Stop('LineCoverage')
    for kind,number,n,start,end,digest in value['elements']:
        if kind not in ('heading','point') or type(number) is not int or number<0:raise Stop('ElementType')
        if not 1<=n<=len(value['lines']) or [n,start,end,digest]!=value['lines'][n-1][:4]:raise Stop('ElementBounds')


def main():
    if json.loads((HERE/'SYNTHETIC_PASS.json').read_text()).get('status')!='PASS':raise Stop('SyntheticGate')
    if (HERE/'FREEZE.json').exists():raise Stop('ExistingResult')
    if git('branch','--show-current')!=b'gl3-v-gibrid\n':raise Stop('Branch')
    if Path(git('rev-parse','--show-toplevel').decode().strip()).resolve()!=ROOT:raise Stop('Workspace')
    json_file('INITIAL_PROTOCOL.json',dict(stage='R21-I',permission='53c573924',commit_R0=COMMIT,
              mode='isolated verified UTF8 structural index only',human_text_access=False))
    refs,ids=frozen_E();git('merge-base','--is-ancestor',COMMIT,'HEAD')
    prepared=[(r,blob(r['path'])) for r in refs]
    all_lines=[];all_elements=[];coverage=[]
    for r,oid in prepared:
        source=subprocess.Popen(['git','cat-file','blob',oid],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        worker=subprocess.Popen([sys.executable,'-B',str(HERE/'worker.py'),r['actual_sha256']],cwd=HERE,
                                stdin=source.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        source.stdout.close();out,err=worker.communicate();code=source.wait()
        if code or worker.returncode or err:
            kind=err.decode('ascii').strip() if re.fullmatch(rb'[A-Za-z]+\n',err) else 'WorkerFailure'
            json_file('FIRST_REFUSAL.json',dict(reference_id=r['reference_id'],path=r['path'],error_class=kind))
            raise Stop('StructuralRefusal')
        value=json.loads(out);validate(value,r['actual_sha256'],int(r['expected_bytes']))
        all_lines.extend([[r['path'],*row] for row in value['lines']])
        all_elements.extend([[r['path'],*row] for row in value['elements']])
        coverage.append([r['reference_id'],r['path'],value['sha256'],value['bytes'],len(value['lines']),
                         len(value['elements']),value['mask_or']])
    csv_file('LINES.csv',('path','line','start','end','sha256','mask'),all_lines)
    csv_file('ELEMENTS.csv',('path','type','number','line','start','end','sha256'),all_elements)
    csv_file('COVERAGE.csv',('reference_id','path','sha256','bytes','lines','elements','mask_or'),coverage)
    limitations=[[r['ordinal'],r['n'],r['pravilo'],r['card_reference_id'],r['amendment_reference_id'],
                  'unknown','missing_safe_section_mask','closed','not_authorized','not_checked'] for r in ids]
    csv_file('R20_F_LIMITATIONS.csv',('ordinal','n','pravilo','card_reference_id','amendment_reference_id',
             'content_status','reason','training_admission','formula_reading','relationship_status'),limitations)
    protocol=dict(status='OWN_R21_I_FROZEN',documents_decoded=len(coverage),lines=len(all_lines),
                  elements=len(all_elements),identifiers=len(ids),text_exposed=False,source_bytes_saved=False,
                  formula_mask=[],semantic_comparison=False,forecast_openings=0,loss_openings=0,
                  element_rule='lexical single-line heading/ordered-point prefix; no semantic Markdown claim')
    json_file('PROTOCOL.json',protocol)
    names=['LINES.csv','ELEMENTS.csv','COVERAGE.csv','R20_F_LIMITATIONS.csv','PROTOCOL.json',
           'INITIAL_PROTOCOL.json','SYNTHETIC_PASS.json','worker.py','run.py','test_structure.py']
    json_file('FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',files={n:sha((HERE/n).read_bytes()) for n in names}))
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as e:
        kind=str(e) if isinstance(e,Stop) else 'TechnicalError'
        json_file('INITIAL_FAILURE.json',dict(error_class=kind))
        print(kind);sys.exit(1)
