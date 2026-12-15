"""R18-B: strict post-export NA annotation; never opens source history."""
from pathlib import Path
import csv,gzip,hashlib,io,json

HERE=Path(__file__).resolve().parent
KEYS={('E2016','2015Q1','22'),('E2018','2015Q1','22')}
METRICS=('mse_pred','mse_constant','gain','residual_mse','zero_fraction','R2')
FILES={'R18_EARLY_LEDGER.csv.gz':'babc2e746b1ef6fdab103a9d19b23ae824366c18d6644e400a6ff4bab82881a6',
       'feature_prediction.csv.gz':'7951ea4f92adac95509aeb18181fbbca645fe5be7e24c8bad30f155e26e9584e'}
MANIFEST='2f01477bab162ebd4f70eb30da677cee3945490c73ff3ce2e4d22c1a55c1c05f'
ALLOWED=set(('FORECAST_SEAL.json.gz PREPARATION.json.gz R18_EARLY_LEDGER.csv.gz codes.csv.gz '
             'coefficients.csv.gz coverage.csv.gz coverage_prepare.csv.gz dates.csv.gz '
             'decision.csv.gz feature_prediction.csv.gz forecasts.csv.gz frozen.csv.gz '
             'price_diagnostics.csv.gz verdict.csv.gz').split())

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def check_digest(path,expected):
    assert sha(path)==expected

def read(path):
    with gzip.open(path,'rt',newline='') as f:
        reader=csv.DictReader(f);return reader.fieldnames,list(reader)

def packed_csv(fields,rows):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields)
    w.writeheader();w.writerows(rows)
    return gzip.compress(s.getvalue().encode(),mtime=0)

def transform(fields,rows,ledger):
    result=[dict(r) for r in rows];found=set();changes=[]
    for pos,(old,new) in enumerate(zip(rows,result)):
        key=tuple(old[k] for k in ('branch','block','h'))
        selected=key in KEYS and (not ledger or old['kind']=='feature_diag')
        if not selected:continue
        assert key not in found;found.add(key)
        assert old['reason']=='missing_feature_name'
        if ledger:
            assert all(old[k]==v for k,v in dict(rule='z_hat/z_bar',ticker='ALL',estimate='none').items())
        for metric in METRICS:
            assert all(old[metric+tail]=='' for tail in ('','_lo','_hi','_status','_reason'))
            new[metric+'_status']='NA';new[metric+'_reason']='missing_feature_name'
        for counter in ('n','zero_residual'):
            assert old[counter]=='';new[counter]='0'
        changed=[k for k in fields if old[k]!=new[k]]
        assert len(changed)==14;changes.append(dict(row=pos,key=key,fields=changed))
    assert found==KEYS and len(changes)==2
    for a,b in zip(rows,result):assert set(a)==set(b)==set(fields)
    assert sum(a[k]!=b[k] for a,b in zip(rows,result) for k in fields)==28
    return result,changes

def main():
    out=HERE/'out';target=HERE/'out_B';assert not target.exists()
    check_digest(out/'manifest.csv.gz',MANIFEST)
    _,manifest=read(out/'manifest.csv.gz')
    assert len(manifest)==14 and {r['file'] for r in manifest}==ALLOWED
    for r in manifest:
        path=out/r['file'];assert path.is_file() and not path.is_symlink()
        check_digest(path,r['sha256'])
    assert all(sha(out/name)==digest for name,digest in FILES.items())
    initial=HERE/'EVALUATE_CHECK_INITIAL.json';check=json.loads(initial.read_text())
    assert check['status']=='FAIL_EXPLICIT_NA_SCHEMA' and len(check['schema_issues'])==16
    card=HERE.parent/'R18_B.md';payload={};all_changes={}
    for name in FILES:
        fields,rows=read(out/name)
        updated,changes=transform(fields,rows,name.startswith('R18_EARLY'))
        payload[name]=packed_csv(fields,updated);all_changes[name]=changes
    target.mkdir()
    for name,data in payload.items():
        with (target/name).open('xb') as f:f.write(data)
    records=[dict(file=name,source_sha256=FILES[name],sha256=sha(target/name),
                  changed_rows=2,changed_cells=28) for name in FILES]
    with (target/'R18_B_MANIFEST.csv.gz').open('xb') as f:
        f.write(packed_csv(list(records[0]),records))
    for name in FILES:
        fields,old=read(out/name);fields2,new=read(target/name)
        expected,_=transform(fields,old,name.startswith('R18_EARLY'))
        assert fields==fields2 and expected==new and sha(out/name)==FILES[name]
    check_digest(out/'manifest.csv.gz',MANIFEST)
    protocol=dict(status='PASS_R18_B_EXPORT_ONLY',card_sha256=sha(card),
                  source_manifest_sha256=MANIFEST,initial_fail_sha256=sha(initial),
                  changed_cells=56,changed_physical_rows=4,logical_rows=2,
                  loss_attempts=144,new_losses=108,repeat_losses=36,ledger_rows=1728,
                  new_evaluations=0,history_openings=0,scientific_status='fail',
                  changes=all_changes,manifest_sha256=sha(target/'R18_B_MANIFEST.csv.gz'))
    with (target/'R18_B_PROTOCOL.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(protocol,indent=2).encode(),mtime=0))
    print(json.dumps(protocol,indent=2))

if __name__=='__main__':main()
