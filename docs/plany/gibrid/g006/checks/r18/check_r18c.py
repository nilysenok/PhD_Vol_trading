"""Independent compact R18-C overlay checker. No history/model imports."""
from pathlib import Path
from fractions import Fraction as Q
from math import isfinite
import csv,gzip,json,hashlib
HERE=Path(__file__).resolve().parent
AUTHOR=HERE.parents[1]/'reserve/r18'
SOURCE_SHA='abe7ad7899f3eda76448e45d99e2f24236448baebd4c47909281d30a964c232a'
MANIFEST_SHA='2f01477bab162ebd4f70eb30da677cee3945490c73ff3ce2e4d22c1a55c1c05f'
FIELDS=('source_row','branch','block','h','ticker','s','next_equal','next_equal_na_reason')


def key(r):return r['branch'],r['block'],int(r['h']),r['ticker'],r['s']


def expected(rows,n=1598):
    seen=set();out=[]
    for i,r in enumerate(rows):
        k=key(r)
        if k in seen:raise ValueError('duplicate original source key')
        seen.add(k)
        if r['ready_T']!='True'or r['ready_meta']!='False':continue
        if r['block']!='2015Q1'or r['branch']not in ('E2016','E2018')or r['h']!='22':raise ValueError('wrong cold source domain')
        if r['next_equal']!=''or r['next_equal_na_reason']!='cold_n_lt22':raise ValueError('nonempty or wrong source reason')
        if not r['z']or not r['z_next']:raise ValueError('missing observed composition')
        a,b=float(r['z']),float(r['z_next'])
        if not(isfinite(a)and isfinite(b)):raise ValueError('nonfinite observed composition')
        direct=a==b;exact=Q(*a.as_integer_ratio())==Q(*b.as_integer_ratio())
        if direct!=exact:raise ArithmeticError('float/integer_ratio comparison')
        out.append(dict(source_row=str(i),branch=r['branch'],block=r['block'],h='22',ticker=r['ticker'],s=r['s'],next_equal=str(exact),next_equal_na_reason=''))
    if len(out)!=n:raise ValueError('exact selected1598 count')
    return out


def verify(rows,overlay,n=1598):
    exp=expected(rows,n)
    if overlay!=exp:raise AssertionError('overlay rows/order/keys/values')
    overrides={key(r):r for r in overlay}
    if len(overrides)!=n:raise AssertionError('unique overlay keys')
    changed=0
    for i,r in enumerate(rows):
        a=overrides.get(key(r));view=dict(r)
        if a:
            if int(a['source_row'])!=i:raise AssertionError('source_row correspondence')
            for k in ('next_equal','next_equal_na_reason'):view[k]=a[k]
            changed+=sum(view[k]!=r[k]for k in view)
        if any(view[k]!=r[k]for k in r if k not in ('next_equal','next_equal_na_reason')):raise AssertionError('unchanged fields')
    if changed!=2*n:raise AssertionError('only two changed metadata fields')
    return dict(rows=n,changed_cells=changed,true=sum(r['next_equal']=='True'for r in overlay),false=sum(r['next_equal']=='False'for r in overlay))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def check_sha(a,b):
    if a!=b:raise AssertionError('R18-C fixed source SHA')


def read_csv(p):
    with gzip.open(p,'rt')as f:r=csv.DictReader(f);return list(r.fieldnames),list(r)


def run():
    p=HERE/'R18C_PERMISSION.json'
    if not p.exists()or json.loads(p.read_text()).get('card_commit')!='53d38e40d':raise PermissionError('separate out_C permission')
    source=AUTHOR/'out';candidate=AUTHOR/'out_C'
    check_sha(sha(source/'forecasts.csv.gz'),SOURCE_SHA);check_sha(sha(source/'manifest.csv.gz'),MANIFEST_SHA)
    allowed={'FORECAST_SEAL.json.gz','PREPARATION.json.gz'}|{name+'.csv.gz'for name in ['R18_EARLY_LEDGER','codes','coefficients','coverage','coverage_prepare','dates','decision','feature_prediction','forecasts','frozen','price_diagnostics','verdict']}
    _,old=read_csv(source/'manifest.csv.gz')
    if{r['file']for r in old}!=allowed:raise AssertionError('fixed source manifest')
    for r in old:check_sha(sha(source/r['file']),r['sha256'])
    _,original=read_csv(source/'forecasts.csv.gz');fields,overlay=read_csv(candidate/'NEXT_EQUAL.csv.gz')
    if fields!=list(FIELDS):raise AssertionError('R18-C fixed overlay header')
    result=verify(original,overlay)
    _,manifest=read_csv(candidate/'MANIFEST.csv.gz')
    if len(manifest)!=1 or manifest[0]['file']!='NEXT_EQUAL.csv.gz':raise AssertionError('R18-C fixed manifest')
    r=manifest[0];check_sha(sha(candidate/'NEXT_EQUAL.csv.gz'),r['sha256']);check_sha(SOURCE_SHA,r['source_sha256'])
    if int(r['rows'])!=1598:raise AssertionError('R18-C manifest count')
    with gzip.open(candidate/'PROTOCOL.json.gz','rt')as f:protocol=json.load(f)
    # The protocol's exact published schema is verified in the final post-schema check.
    result.update(source_sha256=SOURCE_SHA,overlay_sha256=sha(candidate/'NEXT_EQUAL.csv.gz'),status='PASS_EXACT1598_OVERLAY')
    from storage18 import write
    write(HERE/'R18C_CHECK_INITIAL.jsonl.gz',[result]);print('R18_C_EXACT_PASS',result,flush=True)

if __name__=='__main__':run()
