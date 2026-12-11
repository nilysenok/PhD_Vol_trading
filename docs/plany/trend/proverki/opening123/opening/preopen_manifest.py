"""Prepared metadata/hash preflight; actual successful three-phase full required."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
from attest_threephase import attest, MANIFEST_SHA

ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
DOC=ROOT/'docs/plany/trend'
CEL=DOC/'cel'
OUT=Path('/tmp/trend43_open_prepare')
S3='S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv'
S4='S4-H4-p40-m3-L-f0+ove20q50+mf100e50+hDN50+ch126a63top3wS50+dv'
REG_SHA='7b2d335a46792e3b5036f823840b871f495ef9df17ce32b811f405f8a1429b58'
GATE_SHA='571c8f87709321787b8f4c98e886609fa5e7b3c68c9a6647e61127719ff2e112'
PASS=CEL/'propuska.csv'
MANUAL={str(DOC/n) for n in ('PEREDACHA.md','ZHURNAL.md','GATES43.md','CIKLY.md')}
PROOF=('P43; PROVERKA43.md; proverki/proverka43_result.json; '
       'PROVERKA43_UNIT_BOUNDARY.md; three-phase full retry26829 exit0; '
       'pre_open123_manifest.json')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def metadata(path,columns):
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames and set(columns)<=set(reader.fieldnames)
        return [{k:r[k] for k in columns} for r in reader]


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def helper_hashes():
    return {str(OUT/n):sha(OUT/n) for n in
            ('preopen_manifest.py','attest_threephase.py','postopen_proof.py')}


def scientific_evidence():
    audit=('PROVERKA43.md','PROVERKA43_UNIT_BOUNDARY.md',
           'proverki/proverka43_result.json','proverki/proverka43.py',
           'proverki/saved43.py','proverki/own43_core.py','proverki/own43_metrics.py')
    unit=('PLAN.md','trace43_units.py','MANIFEST.json','MANIFEST.sha256.txt',
          'result.json','README_PREPARED.md','POST_READ_VERDICT.md',
          'post_read_verdict.json','GATES.md','run.log','COPY_MANIFEST.json')
    paths={DOC/p for p in audit}|{DOC/'proverki/unittrace43'/p for p in unit}
    assert all(p.is_file() for p in paths),'missing explicitly referred scientific evidence'
    scopes=[str(p.relative_to(ROOT)) for p in sorted(paths)]
    assert not git('status','--porcelain','--untracked-files=all','--',*scopes),'referred scientific proof paths not clean'
    tracked=set(git('ls-files','--',*scopes).splitlines())
    assert all(str(p.relative_to(ROOT)) in tracked for p in paths),'untracked referred proof'
    return {str(p):sha(p) for p in sorted(paths)}


def check_evidence(path):
    assert path.resolve()==Path('/tmp/trend43_full_retry_prepare/check_parent.log').resolve()
    text=path.read_text()
    assert text.rstrip().endswith('OK') and 'ворота: открытий 122' in text
    return {'path':str(path),'sha256':sha(path),'summary':'122 openings; OK','session':58452,
            'exit0_supplied_by_parent':True}


def write_json(path,value):
    with path.open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--go',action='store_true')
    ap.add_argument('--phase',choices=('prepare-pass','freeze'),required=True)
    ap.add_argument('--date',required=True)
    ap.add_argument('--full-output',type=Path,required=True)
    ap.add_argument('--wrapper-session',choices=('26829',),required=True)
    ap.add_argument('--wrapper-exit-code',type=int,choices=(0,),required=True)
    ap.add_argument('--check-log',type=Path,required=True)
    ap.add_argument('--check-exit-code',type=int,choices=(0,),required=True)
    ap.add_argument('--expected-head')
    ap.add_argument('--preflight-sha')
    ap.add_argument('--lifecycle-change',action='append',default=[])
    args=ap.parse_args()
    assert args.go,'PREPARED ONLY; separate root GO required'
    datetime.strptime(args.date,'%Y-%m-%d')
    declared={str((ROOT/p).resolve()) for p in args.lifecycle_change}
    assert declared<=MANUAL,'only explicit manual lifecycle docs may differ after full'
    if args.phase=='prepare-pass':assert not declared,'no pin exceptions before preflight'
    receipt=None
    if args.phase=='freeze':
        assert args.preflight_sha and sha(OUT/'preflight123.json')==args.preflight_sha, 'explicit pre-pass receipt SHA required'
        receipt=json.loads((OUT/'preflight123.json').read_text())
        assert receipt['helper_sha256']==helper_hashes(),'preflight helper changed'
        assert receipt['date']==args.date and receipt['names']==[S3,S4]
        assert sha(OUT/'propuska_before.csv')==receipt['propuska_before_sha256']
        assert sha(OUT/'propuska123.row.csv')==receipt['draft_row_sha256']
        assert PASS.read_bytes()==(OUT/'propuska_before.csv').read_bytes()+(OUT/'propuska123.row.csv').read_bytes(),'pass is not ONE exact appended row'
    full,m=attest(args.full_output,args.wrapper_session,args.wrapper_exit_code,
                  () if receipt is None else declared|{str(PASS)})
    evidence={'full':full,'check':check_evidence(args.check_log)}
    evidence_pins=scientific_evidence()
    if receipt is not None:
        assert evidence_pins==receipt['scientific_evidence_sha256'],'referred scientific proof changed since preflight'
        assert full['proof_file_sha256']==receipt['evidence']['full']['proof_file_sha256'],'full evidence changed since preflight'
        assert full['manifest_sha256']==receipt['evidence']['full']['manifest_sha256']==MANIFEST_SHA
        assert evidence['check']==receipt['evidence']['check'],'CHECK receipt changed'
    registry,gates=CEL/'reestr.csv',CEL/'vorota.csv'
    assert sha(registry)==REG_SHA and sha(gates)==GATE_SHA
    rows=metadata(registry,('num','name'))
    opened=metadata(gates,('num','s3','s4'))
    assert len(rows)==2553 and len(opened)==122
    assert [int(r['num']) for r in opened]==list(range(1,123))
    assert all(sum(r['name']==n for r in rows)==1 for n in (S3,S4))
    assert not any((r['s3'],r['s4'])==(S3,S4) for r in opened)
    assert not (CEL/'vorota'/'123').exists()
    passes=metadata(PASS,('data','s3','s4','proveril'))
    valid=[r for r in passes if (r['s3'],r['s4'])==(S3,S4) and r['data'].strip() and r['proveril'].strip()]
    assert len(valid)<=1,'duplicate valid pass'
    OUT.mkdir(exist_ok=True)
    if args.phase=='prepare-pass':
        assert not valid,'existing valid pass requires separate review'
        assert PASS.read_bytes().endswith(b'\n')
        stream=io.StringIO(newline='')
        csv.writer(stream,lineterminator='\n').writerow((args.date,S3,S4,PROOF))
        draft=stream.getvalue().encode()
        with (OUT/'propuska123.row.csv').open('xb') as f:f.write(draft)
        with (OUT/'propuska_before.csv').open('xb') as f:f.write(PASS.read_bytes())
        lifecycle={}
        folder=OUT/'lifecycle_before';folder.mkdir(exist_ok=False)
        for p in sorted(MANUAL):
            path=Path(p)
            if path.exists():
                snapshot=folder/path.name;shutil.copyfile(path,snapshot)
                lifecycle[p]={'snapshot':str(snapshot),'sha256':sha(path)}
        write_json(OUT/'preflight123.json',{'status':'PREPASS FULL4386 EXACT; root untouched',
            'created_utc':datetime.now(timezone.utc).isoformat(),'head_before':git('rev-parse','HEAD'),
            'date':args.date,'names':[S3,S4],'evidence':evidence,'full_protected_count':4386,
            'scientific_evidence_sha256':evidence_pins,
            'propuska_before_sha256':sha(OUT/'propuska_before.csv'),'draft_row_sha256':hashlib.sha256(draft).hexdigest(),
            'manual_before':lifecycle,'helper_sha256':helper_hashes()})
        return
    assert len(valid)==1 and valid[0]==dict(zip(('data','s3','s4','proveril'),(args.date,S3,S4,PROOF)))
    assert args.expected_head and git('rev-parse',args.expected_head+'^{commit}')==git('rev-parse','HEAD')
    head=git('rev-parse','HEAD');oldhead=receipt['head_before']
    git('merge-base','--is-ancestor',oldhead,head)
    changed=set(git('diff','--name-only',oldhead,head).splitlines())
    permitted={str(Path(p).relative_to(ROOT)) for p in declared|{str(PASS)}}
    # Committing the ALREADY full-tested204b DOC changes no post-full byte.
    permitted.add(str(Path(m['doc_refresh']['path']).relative_to(ROOT)))
    assert changed<=permitted and str(PASS.relative_to(ROOT)) in changed,'undeclared lifecycle commit changes'
    history=[]
    for p in sorted(declared):
        assert p in receipt['manual_before'],'unknown manual baseline'
        prior=receipt['manual_before'][p]
        assert sha(prior['snapshot'])==prior['sha256']
        relative=str(Path(p).relative_to(ROOT))
        committed=subprocess.check_output(['git','show','HEAD:'+relative],cwd=ROOT)
        assert committed==Path(p).read_bytes(),'lifecycle doc not committed'
        if sha(p)!=prior['sha256']:assert relative in changed
        history.append({'path':p,'before_sha256':prior['sha256'],'after_sha256':sha(p)})
    assert not git('status','--porcelain','--',*[str(Path(p).relative_to(ROOT)) for p in MANUAL])
    assert not git('status','--porcelain','--untracked-files=all','--','scripts/trend','tests','docs/plany/trend/cel')
    assert subprocess.check_output(['git','show','HEAD:docs/plany/trend/cel/propuska.csv'],cwd=ROOT)==PASS.read_bytes()
    tracked=set(git('ls-files','--','docs/plany/trend/cel').splitlines())
    for p in CEL.rglob('*'):
        if p.is_file() and p.suffix in ('.csv','.parquet'):assert str(p.relative_to(ROOT)) in tracked
    protected={Path(p) for p in m['protected']}
    protected.update((ROOT/'scripts/trend').glob('*.py'));protected.update((ROOT/'tests').glob('*.py'))
    protected.update(DOC.glob('*.md'));protected.update((DOC/'proverki').rglob('*.py'))
    protected.update((DOC/'proverki').rglob('*.json'))
    protected.update(map(Path,evidence_pins))
    protected.update(p for p in CEL.rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.parquet'))
    protected.update(map(Path,helper_hashes()))
    protected.update(map(Path,full['proof_file_sha256']))
    protected.update((args.check_log,OUT/'preflight123.json',OUT/'propuska_before.csv',OUT/'propuska123.row.csv'))
    before={str(p):sha(p) for p in sorted(protected)}
    stats={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    old_csv=OUT/'old_csv';old_csv.mkdir(exist_ok=False);snapshots=[]
    for p in sorted(CEL.rglob('*.csv')):
        target=old_csv/p.relative_to(CEL);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);assert sha(target)==before[str(p)]
        snapshots.append({'canonical':str(p),'snapshot':str(target),'relative_to_cel':str(p.relative_to(CEL)),'sha256':before[str(p)]})
    assert stats=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    write_json(OUT/'pre_open123_manifest.json',{
        'status':'ACTUAL FINAL PREOPEN SNAPSHOT; not market GO by itself',
        'created_utc':datetime.now(timezone.utc).isoformat(),'head':head,'preflight_head':oldhead,
        'names':[S3,S4],'opening_before':122,'expected_new_number':123,'registry_rows':2553,
        'attempts_before_new_ledgers':2633,'historical_cap43':121,'pass':valid[0],'evidence':evidence,
        'lifecycle_commit_history':{'changed_paths':sorted(changed),'declared_manual':history},
        'protected_sha256':before,'protected_count':len(before),'csv_snapshots':snapshots,
        'full_exit0_source':'root actual wrapper26829 terminal0 plus authentic three-phase/JUnit proof; not one shard',
        'full_baseline_exceptions':'ONE exact pass row plus explicit committed manual lifecycle only',
        'raw_market_note':'Raw market only stat pins; saved byte hashes decoded no prices/metrics.'})


if __name__=='__main__':main()
