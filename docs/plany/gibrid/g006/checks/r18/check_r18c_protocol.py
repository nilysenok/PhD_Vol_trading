"""Frozen C protocol, predecessor B, original outputs and addendum only."""
import gzip,json,re
from check_r18c import HERE,AUTHOR,SOURCE_SHA,MANIFEST_SHA,sha,check_sha,read_csv
from storage18 import write


def run():
    p=HERE/'R18C_PERMISSION.json'
    if not p.exists()or json.loads(p.read_text()).get('card_commit')!='53d38e40d':raise PermissionError('out_C permission')
    root=AUTHOR/'out_C'
    if{f.name for f in root.iterdir()}!={'NEXT_EQUAL.csv.gz','MANIFEST.csv.gz','PROTOCOL.json.gz'}:raise AssertionError('C exactly3 files')
    with gzip.open(root/'PROTOCOL.json.gz','rt')as f:a=json.load(f)
    check_sha(sha(AUTHOR.parent/'R18_C.md'),a['card_sha256']);check_sha(SOURCE_SHA,a['source_sha256']);check_sha(MANIFEST_SHA,a['source_manifest_sha256'])
    check_sha(sha(AUTHOR/'R18_C_CHECK_INITIAL.json'),a['initial_fail_sha256']);check_sha(sha(root/'NEXT_EQUAL.csv.gz'),a['appendix_sha256'])
    check_sha(sha(AUTHOR/'out_B/R18_B_PROTOCOL.json.gz'),a['predecessor_B_protocol_sha256'])
    for key,value in dict(source_row_base=0,rows=1598,history_openings=0,new_evaluations=0,loss_attempts=144,ledger_rows=1728,scientific_status='fail',key=['branch','block','h','ticker','s'],override=['next_equal','next_equal_na_reason']).items():
        if a[key]!=value:raise AssertionError('C protocol '+key)
    with gzip.open(AUTHOR/'out_B/R18_B_PROTOCOL.json.gz','rt')as f:b=json.load(f)
    check_sha(sha(AUTHOR/'out_B/R18_B_MANIFEST.csv.gz'),b['manifest_sha256'])
    _,bm=read_csv(AUTHOR/'out_B/R18_B_MANIFEST.csv.gz')
    expected={'R18_EARLY_LEDGER.csv.gz','feature_prediction.csv.gz'}
    if{r['file']for r in bm}!=expected:raise AssertionError('B fixed manifest')
    for r in bm:check_sha(sha(AUTHOR/'out_B'/r['file']),r['sha256'])
    with gzip.open(AUTHOR/'R18_C_SYNTHETIC_01.txt.gz','rt')as f:log=f.read()
    if not re.search(r'Ran 11 tests.*?OK.*?RC 0',log,re.S):raise AssertionError('C11 author tests')
    addendum=(AUTHOR/'ADDENDUM.md').read_text()
    for token in ('1598','144=108+36','ledger1728','R18-C','53d38e40d'):
        if token not in addendum:raise AssertionError('addendum '+token)
    result=dict(status='PASS_C_PROTOCOL_AND_B_UNCHANGED',rows=1598,changed_cells=3196,author_synthetic_tests=11,own_synthetic_tests=14,new_evaluations=0,
        protocol_sha256=sha(root/'PROTOCOL.json.gz'),addendum_sha256=sha(AUTHOR/'ADDENDUM.md'),
        addendum_note='p7 uses R18-C_CHECK_INITIAL.json; actual fixed name is R18_C_CHECK_INITIAL.json')
    write(HERE/'R18C_PROTOCOL_CHECK_INITIAL.jsonl.gz',[result]);print(result,flush=True)

if __name__=='__main__':run()
