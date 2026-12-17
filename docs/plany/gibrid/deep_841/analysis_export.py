"""Compact human tables from completed deep841 artifacts only; no model inputs."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from .output import decode
from .analysis_helpers import totals,h_record,component_rows,target_carrier,source_carrier

HERE=Path(__file__).parent;INPUT=HERE/'diagnostics';OUT=HERE/'compact_report'
RECEIPT_SHA='d40f5228a179e29f9b548f1490a4a9b9cc6c94aef65c613cd525dc29d5a12d91'


def digest(path):return sha256(path.read_bytes()).hexdigest()


def inputs():
    path=INPUT/'DEEP_RECEIPT.json'
    if digest(path)!=RECEIPT_SHA:raise ValueError('FIXED_DEEP_RECEIPT_CHANGED')
    r=json.loads(path.read_text())
    if r['files']!=54 or len(r['outputs_sha256'])!=55:raise ValueError('FIXED_COMPLETE54_REQUIRED')
    for name,expected in r['outputs_sha256'].items():
        if digest(INPUT/name)!=expected:raise ValueError('FIXED_DEEP_OUTPUT_CHANGED:'+name)
    return r


def csv_bytes(rows):
    text=StringIO(newline='');writer=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows);return text.getvalue().encode()


def run(check=False):
    receipt=inputs();all_rows=[];outer=[];concentration=[];false_up=[];names=[];components=[];h_rows=[];moments=[];sources=[]
    for key in receipt['keys']:
        data=decode(INPUT/(key+'.npz'));branch,block,h=key.split('_');context=dict(branch=branch,block=block,h=int(h))
        hr=h_record(key,data);h_rows.append(hr)
        if data['rich_heldout']['moment'] is not None:
            moments.extend(dict(key=key,geometry_id=hr['geometry_id'],coordinate=j,moment=float(v))
                for j,v in enumerate(data['rich_heldout']['moment']))
        sources.append(dict(key=key,known_origins=data['source']['known_origins'],
            unknown_origins=data['source']['unknown_origins'],unique_observation_dates=data['source']['unique_observation_dates'],
            unique_exact_ratios=data['source']['unique_exact_ratios']))
        for label,row in data['contrasts'].items():
            for grouping,rows in row['profiles'].items():
                item=dict(**context,contrast=label,grouping=grouping,**totals(rows));all_rows.append(item)
                if block in ('2016','2018') and grouping in ('origin','target_date'):outer.append(item)
            if block not in ('2016','2018'):continue
            false_up.append(dict(**context,contrast=label,**{k:v for k,v in row['upward_correction_when_Y_le_control'].items() if k!='interpretation'}))
            names.extend(dict(**context,contrast=label,name=r['group'],gain=-r['ordinary'],n=r['n'],W=r['W']) for r in row['profiles']['name'])
            for grouping,r in row['concentration'].items():
                base=dict(**context,contrast=label,grouping=grouping,original_gain=r['total_gain'])
                concentration.append(dict(**base,k=0,remaining_gain=r['total_gain'],removed_dates=''))
                concentration.extend(dict(**base,k=z['k'],remaining_gain=z['remaining_gain'],removed_dates='|'.join(z['groups'])) for z in r['removed'])
        if block in ('2016','2018'):components.extend(component_rows(key,data))
    summary=decode(INPUT/'summary.npz');targets=target_carrier(summary['target_episodes'])
    source_events=source_carrier(summary['source_update_episodes'])
    tables=dict(all_totals=all_rows,outer_totals=outer,outer_concentration=concentration,
        outer_upward_when_Y_le_control=false_up,outer_names=names,outer_components=components,
        H_diagnostics=h_rows,H_moments=moments,source_coverage=sources,
        target_episode_carrier=targets,source_update_carrier=source_events)
    raw={name+'.csv':csv_bytes(rows) for name,rows in tables.items()}
    evidence=dict(scope='EXISTING_DEEP841_TABLE_EXPORT_ONLY',deep_receipt_sha256=RECEIPT_SHA,
        same_quality_auth_sha256=receipt['evidence']['same_quality_auth_sha256'],
        quality_receipt_sha256=receipt['evidence']['quality_receipt_sha256'],
        local_outputs_sha256=receipt['outputs_sha256'],rows={k:len(v) for k,v in tables.items()},
        code_sha256={p.name:digest(p) for p in (Path(__file__),HERE/'analysis_helpers.py')},
        outputs={name:dict(sha256=sha256(value).hexdigest(),bytes=len(value)) for name,value in raw.items()},
        new_fits=0,new_forecasts=0,source_input_HEAD_reads=0,H_vectors_pooled=False,loss_mask_changed=False)
    raw['EXPORT_MANIFEST.json']=(json.dumps(evidence,sort_keys=True,indent=2)+'\n').encode()
    if not check:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()):raise ValueError('PRESERVE_COMPACT_EXPORT')
    for name,value in raw.items():
        if check:
            if (OUT/name).read_bytes()!=value:raise ValueError('COMPACT_EXPORT_DIFFERS:'+name)
        else:
            with (OUT/name).open('xb') as stream:stream.write(value)
    inputs()
    print(json.dumps(dict(passed=True,rows=evidence['rows'],bytes={k:len(v) for k,v in raw.items()}),sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write',action='store_true');mode.add_argument('--check',action='store_true')
    run(parser.parse_args().check)
