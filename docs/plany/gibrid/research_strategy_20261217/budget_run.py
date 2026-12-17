"""One fixed six-packet DEV hindsight budget; root runs only after review/commit."""
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
from . import budget_math as B

REPO=Path(__file__).resolve().parents[4]
ROOT=REPO/'docs/plany/gibrid'
DEEP=ROOT/'deep_841/diagnostics'
OUT=Path(__file__).resolve().parent/'dev_oracle_budget'
RECEIPT_SHA='d40f5228a179e29f9b548f1490a4a9b9cc6c94aef65c613cd525dc29d5a12d91'
FILES={
 'full_2016_1.npz':'25cd106b468fca96c454e012dc382e716c8848c5177c179a015d7d3f10ce3685',
 'full_2016_5.npz':'86ccdb8f17bed641a66ad0e2650db6d553effe2672330e217657269f435fd613',
 'full_2016_22.npz':'58db1fc16596f88221a9dfc7f2c522254792ecc3f706b27e7f35ba5503990cf3',
 'T2019_2018_1.npz':'e964e9982be4e6857b2231478ebfe8d95254180ec7bd7209fe8dfcdbec6b756a',
 'T2019_2018_5.npz':'93e51182d2e6e4a8dfd82025077516d1bef9f161b2c5107c2e09e3577a19c32d',
 'T2019_2018_22.npz':'08eee03819dd4f55bceae0c5ff8cefc0d108d632d5c2b6a673fcad881110f760'}


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def preflight():
    from models_v2.gl3v.gibrid.a1_input840 import frozen
    for name in ('budget_math.py','budget_run.py','BUDGET_READ_PLAN.md'):frozen(Path(__file__).with_name(name))
    path=DEEP/'DEEP_RECEIPT.json'
    if digest(path)!=RECEIPT_SHA:raise ValueError('BUDGET_FROZEN_DEEP_RECEIPT')
    receipt=json.loads(path.read_text())
    if receipt['scope']!='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY' or receipt['files']!=54 or any(receipt[k] for k in
        ('extra_fits','new_forecasts','extra_quality_candidates','significance_computed','final_panels_read')):raise ValueError('BUDGET_DEEP_SCOPE')
    for filename,expected in FILES.items():
        if receipt['outputs_sha256'][filename]!=expected or digest(DEEP/filename)!=expected:raise ValueError('BUDGET_PACKET_CHANGED:'+filename)
    return dict(scope='FIXED_DEV_HINDSIGHT_CONSTANT_SCALE_BUDGET',deep_receipt_sha256=RECEIPT_SHA,files=FILES,
        baselines=list(B.RULES),partitions=['overall','origin','target_date','name'],new_forecasts=0,predictive_fit=0,
        new_quality_candidates=0,counter_increment=0,final_reads=0,source_HTTP=0)


def store_json(path,value):
    with path.open('x') as stream:json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')


def table(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run():
    permit=preflight();OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):raise ValueError('BUDGET_PRESERVE_PRIOR_RUN')
    store_json(OUT/'RUN_INTENT.json',permit)
    from docs.plany.gibrid.deep_841.output import decode
    from models_v2.gl3v.gibrid.a1_native840 import NAMES
    summaries,groups,carriers=[],[],[]
    for filename in sorted(FILES):
        data=decode(DEEP/filename)
        if tuple(data['names'])!=NAMES:raise ValueError('BUDGET_FIXED17')
        a,b,c=B.analyze(filename[:-4],data);summaries.extend(a);groups.extend(b);carriers.extend(c)
    if len(summaries)!=30:raise ValueError('BUDGET_EXACT30')
    table(OUT/'summary.csv',summaries);table(OUT/'groups.csv',groups);table(OUT/'overlap_counts.csv',B.overlaps(carriers))
    store_json(OUT/'RECEIPT.json',dict(permit,outputs_sha256={p.name:digest(p) for p in OUT.iterdir()},
        summary_rows=30,interpretation='HINDSIGHT_ACTION_CLASS_CAPACITY_NONADDITIVE_NOT_INFORMATION_OR_FORECAST'))
    print('PASS 6 DEV packets/30 baseline rows; hindsight capacity only, no candidate/model/final')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true');mode.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.preflight:preflight();print('PASS frozen six-packet metadata/opaqueSHA only; decode0')
    else:run()
