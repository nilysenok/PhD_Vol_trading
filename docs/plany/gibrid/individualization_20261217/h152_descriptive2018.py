"""One fixed descriptive H152 DEV2018 audit; no raw/archive/model readers."""
import csv
import io
import json
from pathlib import Path
import sys
from . import h152_metadata2018 as meta
from . import h152_descriptive_math as math

HERE=meta.HERE
VALUES=HERE/'h152_dev2018_values'
IDENTITY_SHA='a5ec35d74a9ed09eba603502a1a1a33c0439a89bd674f0ef73fa1876020c38e4'
CSV_SHA={1:'28db008fe7b11a4c77d57e67c3a39effcbf78b5b8673f3ec70a8b3b03ea30966',
    5:'754fea66313164afb1de3b8b858adceac11395e4317df72b704f26ffe4eaf786',
    22:'1c40110456735aa4958fd8dccca0c5bc0926e7d4a9b531b3e3c6426e223d232f'}
BUDGET=meta.REPO/'docs/plany/gibrid/research_strategy_20261217/dev_oracle_budget/summary.csv'
BUDGET_SHA='297eefc4e4d3f104083e08485f315d6fdb00a0e6b9dd900f960a5fd736d9d42c'


def write(path,rows):
    with path.open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(authorized=False):
    if authorized is not True: raise PermissionError('H152_DESCRIPTIVE_ROOT_AUTH_REQUIRED')
    out=HERE/'h152_dev2018_descriptive';out.mkdir(exist_ok=False)
    intent=dict(scope='DESCRIPTIVE_H152_FULL_BRANCH_2018_NOT_T2019_VALIDATION',
        clock='archived current-session information; not09MSK',historical_signature='CURRENT_BYTES_ONLY',
        candidate_procedures=0,diagnostic_baseline_evaluations=3,counter_before=228542,counter_after=228545,
        formal_admission=False,progress_to_goals=False)
    (out/'RUN_INTENT.json').write_text(json.dumps(intent,sort_keys=True,indent=2)+'\n')
    math.require(meta.digest(VALUES/'IDENTITY.json')==IDENTITY_SHA,'IDENTITY_SHA')
    identity=json.loads((VALUES/'IDENTITY.json').read_text())
    math.require(identity['passed'] is True and identity['metrics'] is False,'UNIT_PROOF')
    for h in CSV_SHA:
        math.require(meta.digest(VALUES/f'H152_full_2018_h{h}.csv')==CSV_SHA[h],'CSV_SHA')
    math.require(meta.digest(BUDGET)==BUDGET_SHA,'BUDGET_SHA')
    with BUDGET.open() as stream:
        prior=list(csv.DictReader(stream))
    prior={int(r['h']):r for r in prior if r['baseline']=='LJ' and r['branch']=='T2019' and r['year']=='2018'}
    math.require(set(prior)==set(CSV_SHA),'LJ_SUMMARY_SCOPE')
    summaries,papers=[],[]
    for index,h in enumerate((1,5,22),1):
        with (VALUES/f'H152_full_2018_h{h}.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        math.require(list(rows[0])==['ticker','date','tp','H152_P22','rv'],'COLUMNS')
        for row in rows:
            row['H152_P22']=float(row['H152_P22']);row['rv']=float(row['rv'])
        math.require(len(rows)==identity['records'][str(h)]['rows'],'ROWS')
        exposure=dict(h=h,source_sha256=CSV_SHA[h],diagnostic_number=228542+index,
                      candidate_procedures=0,diagnostic_evaluations=1)
        with (out/'EXPOSURE.jsonl').open('a') as stream:
            stream.write(json.dumps(exposure,sort_keys=True)+'\n');stream.flush()
        summary,pername=math.analyze(rows,meta.NAMES,h)
        old=prior[h]
        summary.update(LJ_prior_m17=float(old['baseline_loss']),
            descriptive_H152_minus_LJ=summary['m17_qlike']-float(old['baseline_loss']),
            LJ_prior_origin_oracle_gain=float(old['origin_oracle_gain']),
            LJ_prior_name_oracle_gain=float(old['name_oracle_gain']),
            LJ_prior_overall_oracle_gain=float(old['overall_oracle_gain']))
        summaries.append(summary);papers.extend(pername)
    write(out/'summary.csv',summaries);write(out/'per51.csv',papers)
    receipt=dict(intent,passed=True,summary_rows=3,per_name_rows=51,
        input_csv_sha256=CSV_SHA,identity_sha256=IDENTITY_SHA,prior_budget_sha256=BUDGET_SHA,
        output_sha256={p.name:meta.digest(p) for p in out.iterdir() if p.is_file()})
    (out/'RECEIPT.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print('PASS descriptive DEV2018 baseline audit3/51; no candidate/model/admission')


if __name__=='__main__':
    if sys.argv[1:]!=['--descriptive-root-authorized']:
        raise SystemExit('CLOSED: exact --descriptive-root-authorized only after root freeze/grant')
    run(True)
