"""Post-QUALITY842 diagnostics on exactly the released arrays; no new trials."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def value_hash(value):
    import numpy as np
    return sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()


def run(root_postquality=False,out=None):
    if root_postquality is not True:raise PermissionError('842_DEEP_ROOT_POSTQUALITY_REQUIRED')
    from models_v2.gl3v.gibrid.dynamic_joint_a import run842_evaluate as qa
    qa.frozen(Path(__file__).resolve())
    c,forecasts,_,bindings=qa.preflight('quality',True);quality=qa.REPO/c['quality_output']
    receipt_path=quality/'QUALITY_RECEIPT.json';qa.frozen(receipt_path)
    receipt=json.loads(receipt_path.read_text())
    if receipt['ledger_rows']!=1404 or receipt['counter_after']!=c['counter_after'] or receipt['independent_proofs']!=bindings:
        raise ValueError('842_DEEP_COMPLETED_MATCHED_QUALITY_REQUIRED')
    intent=json.loads((quality/'RUN_INTENT.json').read_text())
    if intent['config_sha256']!=qa.digest(qa.CONFIG):raise ValueError('842_DEEP_QUALITY_CONFIG_CHANGED')
    for name,digest in receipt['outputs_sha256'].items():
        if qa.digest(quality/name)!=digest:raise ValueError('842_DEEP_QUALITY_TABLE_CHANGED')
    if qa.digest(quality/'EXPOSURE.jsonl')!=receipt['exposure_sha256']:raise ValueError('842_DEEP_EXPOSURE_CHANGED')
    exposure={row['key']:row for row in map(json.loads,(quality/'EXPOSURE.jsonl').read_text().splitlines())}
    if set(exposure)!=set(forecasts['files']):raise ValueError('842_DEEP_EXACT54_EXPOSURES')
    lineage=qa.metadata(c,'lineage');paths={}
    for key in forecasts['files']:
        row=lineage['records'][key]['civil_native'];native=qa.DOC/row['path']
        issued=qa.REPO/c['forecast_root']/forecasts['files'][key]['file']
        if qa.digest(native)!=row['sha256'] or qa.digest(issued)!=forecasts['files'][key]['sha256']:
            raise ValueError('842_DEEP_RELEASED_ARRAY_BYTES_CHANGED')
        paths[key]=(native,issued)
    # All immutable bodies above are checked before the first target decoder.
    output=Path(out) if out is not None else qa.DOC/'deep_842/data';output.mkdir(parents=True,exist_ok=False)
    qa.store(output/'RUN_INTENT.json',dict(scope='DYN842_POSTQUALITY_FIXED_DIAGNOSTICS',quality_receipt_sha256=qa.digest(receipt_path),
        config_sha256=qa.digest(qa.CONFIG),counter_before=receipt['counter_after'],counter_after=receipt['counter_after'],
        new_forecasts=0,extra_fits=0,new_candidates=0))
    try:
        qa.frozen(Path(__file__).parent/'adapter.py');qa.frozen(Path(__file__).parent/'export.py')
        from .adapter import analyze,combine,CONTRASTS
        from .export import tables,narrative
        import numpy as np
        import pandas as pd
        ledger=pd.read_csv(quality/'ledger.csv');blocks={};rows=dict(transport=[],profiles=[],concentration=[],tasks=[])
        for key,(native_path,issued_path) in sorted(paths.items()):
            with np.load(native_path,allow_pickle=False) as data:
                own={field:data[field].copy() for field in ('Y','v','L_J','s','names','tag','block','h','cut','end')}
            with np.load(issued_path,allow_pickle=False) as data:
                issued={field:data[field].copy() for field in ('forecasts','s','names','rules','tag','block','h','cut','end')}
            for field in ('s','names','tag','block','h','cut','end'):np.testing.assert_array_equal(own[field],issued[field])
            e=exposure[key]
            if value_hash(own['Y'])!=e['labels_sha256'] or value_hash(own['L_J'])!=e['forecasts_sha256']['L_J']:
                raise ValueError('842_DEEP_EXACT_RELEASED_Y_LJ_IDENTITY')
            for rule,value in zip(('DYN842_D','DYN842_J'),issued['forecasts']):
                if value_hash(value)!=e['forecasts_sha256'][rule]:raise ValueError('842_DEEP_EXACT_ISSUED_FORECAST_IDENTITY')
            result=analyze(key,issued,own['Y'],own['v'],own['L_J'],dict(independent_train_passed=True,quality_released=True))
            tag,block,h=key.split('_');local=ledger[(ledger.branch==tag)&(ledger.block==block)&(ledger.h==int(h))].set_index('rule').loss
            for record,(label,ci,bi) in zip(result['transport'],CONTRASTS):
                candidate=('DYN842_D','DYN842_J')[ci];control='L_J' if bi is None else ('DYN842_D','DYN842_J')[bi]
                np.testing.assert_allclose(record['ordinary_delta'],local[candidate]-local[control],atol=1e-11,rtol=0.)
            tables(key,result,rows)
            blocks[key]=dict(key=key,transport=result['transport'],contrasts={label:dict(target_event_records=value['target_event_records'])
                for label,value in result['contrasts'].items()})
            print('DEEP842',key,flush=True)
        combined=combine(blocks)
        if len(rows['transport'])!=162 or len(rows['tasks'])!=2754:raise ValueError('842_DEEP_FIXED162_2754_SCOPE')
        hashes={}
        for name,records in rows.items():
            path=output/(name+'.csv')
            with path.open('x') as stream:stream.write(pd.DataFrame(records).to_csv(index=False))
            hashes[path.name]=qa.digest(path)
        annual=[r for r in rows['tasks'] if 'Q' not in r['block']]
        if len(annual)!=306:raise ValueError('842_DEEP_ANNUAL51_PER_BRANCH_CONTRAST')
        with (output/'tasks_outer.csv').open('x') as stream:stream.write(pd.DataFrame(annual).to_csv(index=False))
        hashes['tasks_outer.csv']=qa.digest(output/'tasks_outer.csv')
        qa.store(output/'target_episodes.json',combined['target_episodes']);hashes['target_episodes.json']=qa.digest(output/'target_episodes.json')
        with (output/'ANALIZ.md').open('x') as stream:stream.write(narrative(rows))
        hashes['ANALIZ.md']=qa.digest(output/'ANALIZ.md')
        qa.store(output/'DEEP_RECEIPT.json',dict(completed=True,quality_receipt_sha256=qa.digest(receipt_path),outputs_sha256=hashes,
            blocks=54,contrasts=3,transport_rows=162,outer_task_rows=306,new_candidates=0,extra_fits=0,
            counter_before=receipt['counter_after'],counter_after=receipt['counter_after'],partitions_additive=False,
            cross_h_loss_pooled=False,mechanism='NOT_AVAILABLE_NO_ADDITIONAL_FIT_STATE_READ',final_admission=False))
        return 0
    except BaseException as error:
        qa.store(output/'STOP.json',dict(status='FIRST_DEEP_FAILURE',kind=type(error).__name__,reason=str(error)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root-postquality',action='store_true');parser.add_argument('--out')
    args=parser.parse_args()
    if not args.root_postquality:print('DEFAULT DENY: actual completed QUALITY842 and root postquality purpose required')
    else:raise SystemExit(run(True,args.out))
