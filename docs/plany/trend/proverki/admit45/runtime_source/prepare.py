"""Metadata-only freeze. Never imports the scientific engine or reads prices."""
import ast,csv,hashlib,io,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
SRC=ROOT/'docs/plany/trend/cel'
OLD=Path('/tmp/trend44_runtime_preflight_fix/runtime/MANIFEST.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    m=json.loads(Path('/tmp/trend45_runtime_prepare/MANIFEST.draft.json').read_text())
    old=json.loads(OLD.read_text())
    assert m['cap45']==123 and m['prefix_rows']==2577
    assert sha(SRC/'reestr.csv')==m['prefix_sha256']
    assert len(list(csv.DictReader(io.StringIO((SRC/'reestr.csv').read_text()))))==2577
    assert sha('/tmp/trend45_impl/implementation.patch')==m['source45_patch_sha256']
    assert sha('/tmp/trend45_impl/FILES.json')==m['source45_FILES_sha256']
    frozen={}
    for r in json.loads(Path('/tmp/trend45_impl/FILES.json').read_text()):
        after=Path('/tmp/trend45_impl')/r['path'];before=ROOT/r['path']
        assert sha(after)==r['sha256']
        if r['before_sha256'] is None:assert not before.exists()
        else:assert sha(before)==r['before_sha256']
        ast.parse(after.read_text());frozen[str(after)]=sha(after)
    test_hashes={}
    for row in Path('/tmp/trend45_tests/TEST_FILES.sha256').read_text().splitlines():
        digest,name=row.split();p=Path('/tmp/trend45_tests')/name
        assert sha(p)==digest
        test_hashes[str(p)]=digest
    log=Path('/tmp/trend45_tests/parent_green.log')
    assert '115 passed, 1 deselected' in log.read_text()
    # Existing stage tests have historical provenance; this is not a new test execution.
    for path,stat in old['precount_input_stat_after'].items():
        s=Path(path).stat()
        actual=dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
        assert actual==stat,path
    m['precount_input_stat_after']=old['precount_input_stat_after']
    m['precount_bounded_frames']=old['precount_bounded_frames']
    for name,digest in old['control_series_sha256'].items():
        p=SRC/name/'daily.parquet';assert sha(p)==digest
    m['control_series_sha256']=old['control_series_sha256']
    current=(SRC/'vorota.csv').read_bytes()
    historical=Path('/tmp/trend124_gate_prepare/old_csv/vorota.csv').read_bytes()
    assert sha('/tmp/trend124_gate_prepare/old_csv/vorota.csv')==m['gate_sha256']
    assert current.startswith(historical)
    parsed=list(csv.DictReader(io.StringIO(current.decode())))
    assert len(parsed)==124 and len(list(csv.DictReader(io.StringIO(historical.decode()))))==123
    assert int(parsed[-1]['num'])==124
    m.update(gate_rows=124,gate_sha256=sha(SRC/'vorota.csv'),historical_cap123_sha256=hashlib.sha256(historical).hexdigest(),
             test_hashes=test_hashes,runtime_ready=True,status='METADATA FROZEN; separate parent acceptance AND per-stage GO mandatory',
             inherited_input_fingerprint_manifest=dict(path=str(OLD),sha256=sha(OLD)),
             inherited_test_receipt=dict(path=str(log),sha256=sha(log),result='115 passed, 1 deselected; historical receipt, no new test run'))
    for p in list((ROOT/'scripts/trend').glob('*.py'))+[ROOT/'docs/plany/trend/CEL_KARTOCHKA.md',SRC/'reestr.csv',SRC/'vorota.csv']:
        frozen[str(p)]=sha(p)
    for p in (SRC/'vorota/124').glob('*.parquet'):frozen[str(p)]=sha(p)
    for p in [SRC/'vorota_bd.csv',SRC/'vorota_dop.csv',SRC/'vorota_k.csv',Path('/tmp/trend124_gate_prepare/post_open124_proof.json')]:frozen[str(p)]=sha(p)
    for p in [HERE/'runner.py',HERE/'runtime_body.py',HERE/'prepare.py',Path('/tmp/trend45_impl/FILES.json'),Path('/tmp/trend45_impl/implementation.patch'),log,OLD]:frozen[str(p)]=sha(p)
    frozen.update(test_hashes)
    m['frozen']=frozen
    (HERE/'MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n')
    print('PASS metadata-only freeze; no price payload read; '+sha(HERE/'MANIFEST.json'))
if __name__=='__main__':main()
