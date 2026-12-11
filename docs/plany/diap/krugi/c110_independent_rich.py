"""One coordinated finite GENERATED C110 wave; no historical loader or file inputs."""
import argparse
import json
import re
import time
from pathlib import Path
import pandas as pd
from c104_artifacts import canonical,durable_json,file_sha

SMALL_COMMAND='python3 -m pytest tests/diap/test_c110_research.py tests/diap/test_c110_integration.py tests/diap/test_c110_contract_edges.py -q'


def small_proof(log):
    from c110_independent_provenance import bindings,FACTS,environment,ROOT
    from c110_provenance import contracts
    text=Path(log).read_text();match=re.search(r'(\d+) passed in ([0-9.]+)s',text)
    if not match or re.search(r'\b(FAILED|ERRORS|failed)\b',text):raise ValueError('successful actual small preflight log required')
    facts={str(p.relative_to(ROOT)):file_sha(p) for p in contracts()}
    facts.update({p:file_sha(ROOT/p) for p in FACTS})
    return dict(status='PASS',generated_fixture_authorization_only=True,actual_R_authorized=False,
        check=dict(command=SMALL_COMMAND,returncode=0,stdout=text,stderr='',elapsed_seconds=float(match[2])),
        code_sha256=bindings(),contract_sha256=facts,environment=environment(),card_sha256=file_sha(ROOT/FACTS[0]))


def snapshots(out):
    root=Path(out)/'selected';events=[json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    report={}
    for row in events:
        if row['status']!='SUCCESS' or row['name'].startswith('control'):continue
        manifest=json.loads((root/row['manifest']).read_text());view=manifest['views']['primary'];name=row['name']
        modes=pd.read_parquet(root/view['artifacts']['modes']['path'])
        if modes.empty:raise ValueError('every genuine generated centre must really enter')
        expected='DETERMINISTIC' if name.endswith('3') else 'VALID_PAIR' if name.endswith('1') else 'VALID_SHRINK'
        if set(modes['mode'])!={expected}:raise ValueError('genuine trained/deterministic path not exercised')
        item=dict(entries=len(modes),mode=expected)
        if not name.endswith('3'):
            models=pd.read_parquet(root/view['artifacts']['model_states']['path'])
            if not (models.n>=1000).all() or set(models.status)!={'VALID'}:raise ValueError('genuine closed support1000 required, not padding')
            papers=pd.read_parquet(root/view['artifacts']['samples']['path'])
            selected=papers[(papers.status=='closed')&(pd.to_datetime(papers.label_end)<pd.Timestamp('2015-01-01'))]
            if selected.sample_id.nunique()<1000 or selected.y_exc.astype(float).nunique()<2:raise ValueError('genuine variable whole labels not established')
            item['model_years']=models[['year','n','status']].to_dict('records')
            item['closed_pre2015']=len(selected)
        report[name]=item
    if len(report)!=6:raise ValueError('all six fixed centres required')
    return report


def run(out,small_log):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    proof=small_proof(small_log);before=dict(proof['code_sha256']);out.mkdir(parents=True,exist_ok=False)
    durable_json(out/'small_authorization.json',proof);durable_json(out/'wave_START.json',dict(kind='generated258dates',actual_market_reads=0))
    started=time.monotonic()
    try:
        from c110_independent_fixtures import markets,cash_control
        from c110_reproduce import run as author_run,verify_artifacts as author_verify
        from c110_independent import run as own_run
        from c110_independent_saved import verify as own_verify
        from c110_independent_compare import compare
        full,std,original,sources=markets(258);loader=lambda:(full,std,original,sources)
        operations={'S5':{'synthetic_cash':True},'S6':{'synthetic_cash':True}}
        common=dict(loader=loader,accounting_root=out/'synthetic_accounting',control_callback=lambda strategy:cash_control(full,std,original))
        author_run(out/'author','C110_ROOT_GO',out/'small_authorization.json',operations=operations,**common)
        own_run(out/'independent','C110_ROOT_GO',out/'small_authorization.json',descriptors=operations,**common)
        author_checked=author_verify(out/'author');own_checked=own_verify(out/'independent')
        matching=compare(out/'independent',out/'author')
        result=dict(status='PASS',author=author_checked,independent=own_checked,matching=matching,
            genuine=dict(author=snapshots(out/'author'),independent=snapshots(out/'independent')),
            actual_market_reads=0,actual_R_authorized=False,synthetic_callbacks=16,elapsed_seconds=time.monotonic()-started)
        from c110_independent_provenance import bindings
        if before!=bindings():raise ValueError('source changed during single coordinated wave')
        durable_json(out/'wave_PASS.json',result)
        return result
    except BaseException as error:
        durable_json(out/'wave_ERROR.json',dict(status='ERROR',exception=type(error).__name__,message=str(error),elapsed_seconds=time.monotonic()-started))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True);parser.add_argument('--small-log',required=True)
    args=parser.parse_args(argv);print(canonical(run(args.out,args.small_log)))


if __name__=='__main__':main()
