"""R18-C: only Boolean metadata from the sealed own CSV, no history."""
from pathlib import Path
import csv,gzip,hashlib,io,json,math

HERE=Path(__file__).resolve().parent
SOURCE='abe7ad7899f3eda76448e45d99e2f24236448baebd4c47909281d30a964c232a'
MANIFEST='2f01477bab162ebd4f70eb30da677cee3945490c73ff3ce2e4d22c1a55c1c05f'
KEY=('branch','block','h','ticker','s')
FIELDS=('source_row',)+KEY+('next_equal','next_equal_na_reason')
ALLOWED=set(('FORECAST_SEAL.json.gz PREPARATION.json.gz R18_EARLY_LEDGER.csv.gz codes.csv.gz '
             'coefficients.csv.gz coverage.csv.gz coverage_prepare.csv.gz dates.csv.gz '
             'decision.csv.gz feature_prediction.csv.gz forecasts.csv.gz frozen.csv.gz '
             'price_diagnostics.csv.gz verdict.csv.gz').split())

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def check_sha(path,digest):assert sha(path)==digest

def table(path):
    with gzip.open(path,'rt',newline='') as f:
        reader=csv.DictReader(f);return reader.fieldnames,list(reader)

def pack(fields,rows):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields)
    w.writeheader();w.writerows(rows)
    return gzip.compress(s.getvalue().encode(),mtime=0)

def equality(z,znext):
    assert z!='' and znext!=''
    a,b=float(z),float(znext)
    assert math.isfinite(a) and math.isfinite(b)
    an,ad=a.as_integer_ratio();bn,bd=b.as_integer_ratio()
    result=an*bd==bn*ad;assert result==(a==b)
    return str(result)

def selected(r):
    assert r['ready_T'] in ('True','False') and r['ready_meta'] in ('True','False')
    return r['ready_T']=='True' and r['ready_meta']=='False'

def build(rows,expected=1598):
    result=[];keys=set()
    for pos,r in enumerate(rows):
        key=tuple(r[k] for k in KEY);assert key not in keys;keys.add(key)
        if not selected(r):continue
        assert r['branch'] in ('E2016','E2018') and r['block']=='2015Q1' and r['h']=='22'
        assert r['next_equal']=='' and r['next_equal_na_reason']=='cold_n_lt22'
        out=dict(source_row=pos,**{k:r[k] for k in KEY})
        out.update(next_equal=equality(r['z'],r['z_next']),next_equal_na_reason='')
        result.append(out)
    assert len(result)==expected
    return result

def verify_join(rows,app,expected=1598):
    assert len(app)==expected
    indexes=set();keys=set()
    for a in app:
        pos=int(a['source_row']);assert pos not in indexes and 0<=pos<len(rows);indexes.add(pos)
        r=rows[pos];key=tuple(a[k] for k in KEY)
        assert key not in keys;keys.add(key)
        assert key==tuple(r[k] for k in KEY) and selected(r)
        assert a['next_equal']==equality(r['z'],r['z_next']) and a['next_equal_na_reason']==''
        view=dict(r);view.update(next_equal=a['next_equal'],next_equal_na_reason='')
        assert {k for k in r if r[k]!=view[k]}=={'next_equal','next_equal_na_reason'}
    assert indexes=={i for i,r in enumerate(rows) if selected(r)}

def main():
    source=HERE/'out';target=HERE/'out_C';assert not target.exists()
    check_sha(source/'manifest.csv.gz',MANIFEST)
    _,manifest=table(source/'manifest.csv.gz')
    assert len(manifest)==14 and {r['file'] for r in manifest}==ALLOWED
    for r in manifest:
        path=source/r['file'];assert path.is_file() and not path.is_symlink();check_sha(path,r['sha256'])
    path=source/'forecasts.csv.gz';check_sha(path,SOURCE);_,rows=table(path)
    cold=[r for r in rows if selected(r)];assert len(cold)==1598
    initial=HERE/'R18_C_CHECK_INITIAL.json'
    record=dict(status='FAIL_NEXT_EQUAL_COLD',rows=1598,source_sha256=SOURCE,
                reason='next_equal empty despite observed finite z and z_next')
    with initial.open('x') as f:json.dump(record,f,indent=2)
    app=build(rows);verify_join(rows,app)
    predecessor=HERE/'out_B/R18_B_PROTOCOL.json.gz';b_sha=sha(predecessor)
    target.mkdir()
    with (target/'NEXT_EQUAL.csv.gz').open('xb') as f:f.write(pack(FIELDS,app))
    fields,reloaded=table(target/'NEXT_EQUAL.csv.gz');assert fields==list(FIELDS)
    verify_join(rows,reloaded)
    records=[dict(file='NEXT_EQUAL.csv.gz',sha256=sha(target/'NEXT_EQUAL.csv.gz'),rows=1598,source_sha256=SOURCE)]
    with (target/'MANIFEST.csv.gz').open('xb') as f:f.write(pack(tuple(records[0]),records))
    for r in manifest:check_sha(source/r['file'],r['sha256'])
    check_sha(predecessor,b_sha)
    protocol=dict(status='PASS_R18_C_METADATA_ONLY',card_sha256=sha(HERE.parent/'R18_C.md'),
                  source_sha256=SOURCE,source_manifest_sha256=MANIFEST,
                  initial_fail_sha256=sha(initial),appendix_sha256=records[0]['sha256'],
                  predecessor_B_protocol_sha256=b_sha,key=list(KEY),source_row_base=0,
                  rows=1598,override=['next_equal','next_equal_na_reason'],
                  history_openings=0,new_evaluations=0,loss_attempts=144,ledger_rows=1728,
                  scientific_status='fail',independent_comparison='in_progress')
    with (target/'PROTOCOL.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(protocol,indent=2).encode(),mtime=0))
    print(json.dumps(protocol,indent=2))

if __name__=='__main__':main()
