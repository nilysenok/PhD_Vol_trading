"""Own frozen indices to an isolated extractor; operation metadata only returns."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,gzip,hashlib,io,json,re,subprocess,sys
from worker import WORDS,OPS,GROUPS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
HEX=re.compile(r'[0-9a-f]{64}\Z')
PATH=re.compile(r'docs/plany/gibrid/kartochki/K[0-9][A-Za-z0-9_.-]*\.md\Z')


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


def frozen(folder,names):
    base=HERE.parent/folder;seal=json.loads((base/'FREEZE.json').read_text());result={}
    if seal['status']!='FROZEN_BEFORE_COMPARISON':raise Stop('FreezeStatus')
    for name in names:
        path=base/name
        if path.is_symlink():raise Stop('FrozenLink')
        data=path.read_bytes()
        if sha(data)!=seal['files'][name]:raise Stop('FrozenMetadataSHA')
        result[name]=data
    return result


def table(data):return list(csv.DictReader(io.StringIO(data.decode('utf-8'),newline='')))


def inputs():
    e=frozen('r20e',('DOC_HASHES.csv','PROTOCOL.json'))
    i=frozen('r21i',('LINES.csv','COVERAGE.csv','PROTOCOL.json'))
    if json.loads(e['PROTOCOL.json'])['commit_R0']!=COMMIT:raise Stop('ERevision')
    refs=table(e['DOC_HASHES.csv']);coverage=table(i['COVERAGE.csv']);lines=table(i['LINES.csv'])
    if len(refs)!=122 or len(coverage)!=122:raise Stop('DocumentCoverage')
    by_path={r['path']:r for r in refs};configs={}
    if len(by_path)!=122:raise Stop('DuplicatePath')
    for r in coverage:
        path=r['path'];ref=by_path.get(path)
        if ref is None or path in configs or PATH.fullmatch(path) is None or '..' in path:raise Stop('PathBinding')
        if ref['commit']!=COMMIT or ref['status']!='verified_sha256':raise Stop('EStatus')
        if r['sha256']!=ref['actual_sha256'] or r['sha256']!=ref['expected_sha256']:raise Stop('RevisionBinding')
        configs[path]=dict(sha256=r['sha256'],bytes=int(r['bytes']),lines=[],expected_lines=int(r['lines']))
    for r in lines:
        if r['path'] not in configs:raise Stop('OutsideIndex')
        configs[r['path']]['lines'].append([int(r['line']),int(r['start']),int(r['end']),r['sha256'],int(r['mask'])])
    for c in configs.values():
        if len(c['lines'])!=c['expected_lines']:raise Stop('LineCount')
        end=0
        for expected,row in enumerate(c['lines'],1):
            n,start,stop,digest,mask=row
            if n!=expected or start!=end or not start<stop<=c['bytes']:raise Stop('IndexBounds')
            if HEX.fullmatch(digest) is None or not 0<=mask<(1<<len(WORDS)):raise Stop('IndexType')
            end=stop
        if end!=c['bytes']:raise Stop('IndexCoverage')
    return configs


def blob(path):
    fields=git('ls-tree','--full-tree','-z',COMMIT,'--',path).split(b'\0')
    if len(fields)!=2 or fields[1]:raise Stop('TreeMultiplicity')
    parts=fields[0].split(b'\t')
    if len(parts)!=2 or parts[1]!=path.encode():raise Stop('TreeSubstitution')
    mode,kind,oid=parts[0].split(b' ')
    if mode not in (b'100644',b'100755') or kind!=b'blob':raise Stop('NotOrdinary')
    if re.fullmatch(b'[0-9a-f]{40}',oid) is None:raise Stop('TreeObject')
    return oid.decode('ascii')


def validate(value,config):
    if set(value)!=set(('sha256','bytes','calls','summary')):raise Stop('WorkerSchema')
    if value['sha256']!=config['sha256'] or value['bytes']!=config['bytes']:raise Stop('WorkerIdentity')
    summary=value['summary'];calls=value['calls'];previous=(0,0)
    if set(summary)!=set(('eligible','matched','calls','nested','ops')):raise Stop('SummarySchema')
    for n,start,end,op,depth in calls:
        if any(type(x) is not int for x in (n,start,end,depth)):raise Stop('CallType')
        if op not in OPS or not 1<=n<=len(config['lines']) or not 0<=depth<len(calls):raise Stop('CallKind')
        row=config['lines'][n-1]
        if not row[1]<=start<end<=row[2] or end-start!=len(op.encode()):raise Stop('CallBounds')
        if row[4]>>39 or (n,start)<=previous:raise Stop('CallEligibilityOrOrder')
        previous=(n,start)
    if any(type(summary[k]) is not int for k in ('eligible','matched','calls','nested')):raise Stop('SummaryType')
    if not 0<=summary['matched']<=summary['eligible']<=len(config['lines']):raise Stop('SummaryBounds')
    if summary['calls']!=len(calls) or summary['matched']!=len({r[0] for r in calls}):raise Stop('SummaryCalls')
    if summary['nested']!=sum(r[4]>0 for r in calls):raise Stop('SummaryNested')
    if summary['ops']!='|'.join(sorted({r[3] for r in calls})):raise Stop('SummaryOps')


def main():
    if json.loads((HERE/'SYNTHETIC_PASS.json').read_text()).get('status')!='PASS':raise Stop('SyntheticGate')
    if (HERE/'FREEZE.json').exists():raise Stop('ExistingResult')
    if git('branch','--show-current')!=b'gl3-v-gibrid\n':raise Stop('Branch')
    if Path(git('rev-parse','--show-toplevel').decode().strip()).resolve()!=ROOT:raise Stop('Workspace')
    json_file('INITIAL_PROTOCOL.json',dict(stage='R21-II',permission='53227e8ec',commit_R0=COMMIT,
              mode='isolated positive operation-name projection only',argument_text_exposed=False))
    configs=inputs();git('merge-base','--is-ancestor',COMMIT,'HEAD')
    prepared=[(path,blob(path)) for path in configs]
    config_path=HERE/'INPUT_METADATA.json.gz'
    with config_path.open('xb') as f:f.write(gzip.compress(json.dumps(configs).encode(),mtime=0))
    calls=[];summaries=[];group_masks=Counter();group_docs=[0,0,0]
    other=set(OPS)-set.union(*GROUPS);other_calls=Counter();other_docs=Counter()
    for path,oid in prepared:
        source=subprocess.Popen(['git','cat-file','blob',oid],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        worker=subprocess.Popen([sys.executable,'-B',str(HERE/'worker.py'),str(config_path),path],cwd=HERE,
                                stdin=source.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        source.stdout.close();out,err=worker.communicate();code=source.wait()
        if code or worker.returncode or err:
            error=err.decode('ascii').strip() if re.fullmatch(rb'[A-Za-z]+ line=[0-9]+\n',err) else 'WorkerFailure'
            json_file('FIRST_REFUSAL.json',dict(path=path,error_class=error));raise Stop('ExtractionRefusal')
        try:value=json.loads(out);validate(value,configs[path])
        except Exception as e:
            kind=str(e) if isinstance(e,Stop) else 'WorkerMetadata'
            json_file('FIRST_REFUSAL.json',dict(path=path,error_class=kind));raise Stop('ExtractionRefusal')
        s=value['summary']
        calls.extend([[path,*r] for r in value['calls']])
        summaries.append([path,s['eligible'],s['matched'],s['calls'],s['nested'],s['ops']])
        unique={r[3] for r in value['calls']};mask=sum(1<<j for j,g in enumerate(GROUPS) if unique&g)
        group_masks[mask]+=1
        for j,g in enumerate(GROUPS):group_docs[j]+=bool(unique&g)
        for op in unique&other:other_docs[op]+=1
        other_calls.update(r[3] for r in value['calls'] if r[3] in other)
    csv_file('OPERATIONS.csv',('path','line','start','end','op','depth'),calls)
    csv_file('DOCUMENTS.csv',('path','eligible','matched','calls','nested','ops'),summaries)
    csv_file('GROUP_MASKS.csv',('mask','documents'),[[mask,group_masks[mask]] for mask in range(8)])
    csv_file('GROUPS.csv',('group','documents'),[[i+1,group_docs[i]] for i in range(3)])
    csv_file('OTHER_OPS.csv',('op','documents','calls'),[[op,other_docs[op],other_calls[op]] for op in sorted(other)])
    protocol=dict(status='OWN_R21_II_FROZEN',documents=len(summaries),calls=len(calls),
                  matched_lines=sum(r[2] for r in summaries),eligible_lines=sum(r[1] for r in summaries),
                  nested=sum(r[5]>0 for r in calls),source_text_exposed=False,argument_values_exposed=False,
                  source_bytes_saved=False,method_comparison=False,identity_claims=False,
                  R20_F_changed=False,forecast_openings=0,loss_openings=0)
    json_file('PROTOCOL.json',protocol)
    names=['OPERATIONS.csv','DOCUMENTS.csv','GROUP_MASKS.csv','GROUPS.csv','OTHER_OPS.csv',
           'PROTOCOL.json','INITIAL_PROTOCOL.json','INPUT_METADATA.json.gz','SYNTHETIC_PASS.json',
           'worker.py','run.py','test_operations.py']
    json_file('FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',files={n:sha((HERE/n).read_bytes()) for n in names}))
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as e:
        kind=str(e) if isinstance(e,Stop) else 'TechnicalError'
        json_file('INITIAL_FAILURE.json',dict(error_class=kind));print(kind);sys.exit(1)
