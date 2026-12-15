"""Independent R18-B exact-cell checker. No history or author implementation."""
from copy import deepcopy
import hashlib,csv,gzip,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
AUTHOR=HERE.parents[1]/'reserve/r18'
METRICS=('mse_pred','mse_constant','gain','residual_mse','zero_fraction','R2')
TARGETS={('E2016','2015Q1','22'),('E2018','2015Q1','22')}
SOURCE={'manifest.csv.gz':'2f01477bab162ebd4f70eb30da677cee3945490c73ff3ce2e4d22c1a55c1c05f',
 'R18_EARLY_LEDGER.csv.gz':'babc2e746b1ef6fdab103a9d19b23ae824366c18d6644e400a6ff4bab82881a6',
 'feature_prediction.csv.gz':'7951ea4f92adac95509aeb18181fbbca645fe5be7e24c8bad30f155e26e9584e'}


def expected(rows,ledger=False):
    out=deepcopy(rows);seen=set();changes=[]
    for i,r in enumerate(rows):
        if ledger and not(r['kind']=='feature_diag'and r['rule']=='z_hat/z_bar'and r['ticker']=='ALL'and r['estimate']=='none'):continue
        key=r['branch'],r['block'],r['h']
        if key not in TARGETS:continue
        if key in seen:raise ValueError('duplicate R18-B key')
        seen.add(key)
        if r['reason']!='missing_feature_name':raise ValueError('R18-B reason')
        for m in METRICS:
            if any(r[m+s]!=''for s in ('','_lo','_hi','_status','_reason')):raise ValueError('nonempty R18-B metric source')
            for field,value in [(m+'_status','NA'),(m+'_reason','missing_feature_name')]:
                out[i][field]=value;changes.append((i,field,'',value))
        for field in ('n','zero_residual'):
            if r[field]!='':raise ValueError('nonempty R18-B counter')
            out[i][field]='0';changes.append((i,field,'','0'))
    if seen!=TARGETS or len(changes)!=28:raise ValueError('R18-B exactly two rows/28cells')
    return out,changes


def verify(source,candidate,ledger=False):
    target,changes=expected(source,ledger)
    if len(candidate)!=len(source)or candidate!=target:raise AssertionError('not exactly registered R18-B transform')
    actual=[(i,k,r[k],candidate[i][k])for i,r in enumerate(source)for k in r if r[k]!=candidate[i][k]]
    if actual!=changes:
        if set(actual)!=set(changes):raise AssertionError('R18-B change list')
    return dict(changed_rows=len({r[0]for r in actual}),changed_cells=len(actual))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()


def check_sha(actual,expected):
    if actual!=expected:raise AssertionError('R18-B source SHA')


def read_csv(path):
    with gzip.open(path,'rt')as f:
        r=csv.DictReader(f);return list(r.fieldnames),list(r)


def run():
    token=HERE/'R18B_PERMISSION.json'
    if not token.exists()or json.loads(token.read_text()).get('card_commit')!='3bbed310a':raise PermissionError('separate out_B signal')
    source=AUTHOR/'out';candidate=AUTHOR/'out_B';results=[]
    allowed={'FORECAST_SEAL.json.gz','PREPARATION.json.gz'}|{name+'.csv.gz'for name in ['R18_EARLY_LEDGER','codes','coefficients','coverage','coverage_prepare','dates','decision','feature_prediction','forecasts','frozen','price_diagnostics','verdict']}
    _,old_manifest=read_csv(source/'manifest.csv.gz')
    if {r['file']for r in old_manifest}!=allowed:raise AssertionError('R18-B fixed source whitelist')
    for r in old_manifest:check_sha(sha(source/r['file']),r['sha256'])
    expected_files={'R18_EARLY_LEDGER.csv.gz','feature_prediction.csv.gz','R18_B_MANIFEST.csv.gz','R18_B_PROTOCOL.json.gz'}
    if {p.name for p in candidate.iterdir()}!=expected_files:raise AssertionError('R18-B exactly4 files')
    for name,value in SOURCE.items():check_sha(sha(source/name),value)
    for name,ledger in [('R18_EARLY_LEDGER.csv.gz',True),('feature_prediction.csv.gz',False)]:
        fields,a=read_csv(source/name);fields2,b=read_csv(candidate/name)
        if fields!=fields2:raise AssertionError('R18-B headers/order')
        result=verify(a,b,ledger);result.update(file=name,source_sha256=SOURCE[name],sha256=sha(candidate/name));results.append(result)
    if sum(r['changed_cells']for r in results)!=56:raise AssertionError('R18-B total56cells')
    _,manifest=read_csv(candidate/'R18_B_MANIFEST.csv.gz')
    if len(manifest)!=2 or{r['file']for r in manifest}!={r['file']for r in results}:raise AssertionError('R18-B fixed manifest')
    for r in results:
        a=next(x for x in manifest if x['file']==r['file'])
        for field in ('source_sha256','sha256','changed_rows','changed_cells'):
            if str(r[field])!=a[field]:raise AssertionError('R18-B manifest '+field)
    with gzip.open(candidate/'R18_B_PROTOCOL.json.gz','rt')as f:protocol=json.load(f)
    check_sha(sha(AUTHOR.parent/'R18_B.md'),protocol['card_sha256'])
    check_sha(SOURCE['manifest.csv.gz'],protocol['source_manifest_sha256'])
    check_sha(sha(AUTHOR/'EVALUATE_CHECK_INITIAL.json'),protocol['initial_fail_sha256'])
    check_sha(sha(candidate/'R18_B_MANIFEST.csv.gz'),protocol['manifest_sha256'])
    for field,v in dict(changed_cells=56,changed_physical_rows=4,logical_rows=2,loss_attempts=144,new_losses=108,repeat_losses=36,ledger_rows=1728,new_evaluations=0,history_openings=0).items():
        if protocol[field]!=v:raise AssertionError('R18-B protocol '+field)
    if protocol['scientific_status']!='fail':raise AssertionError('R18-B scientific status')
    for name in ['R18_EARLY_LEDGER.csv.gz','feature_prediction.csv.gz']:
        _,rows=read_csv(source/name);_,changes=expected(rows,name.startswith('R18_EARLY'))
        expected_changes=[]
        for i in sorted({r[0]for r in changes}):
            row=rows[i];fields=[k for k in row if any(r[0]==i and r[1]==k for r in changes)]
            expected_changes.append(dict(row=i,key=[row[k]for k in ('branch','block','h')],fields=fields))
        if expected_changes!=protocol['changes'][name]:raise AssertionError('R18-B exact protocol changes')
    from storage18 import write
    write(HERE/'R18B_CHECK_INITIAL.jsonl.gz',results)
    print('R18_B_EXACT_PASS',results,flush=True)

if __name__=='__main__':run()
