"""Own old S metadata inventory only. No replay or numerical estimates."""
from pathlib import Path
import gzip
import hashlib
import json

HERE=Path(__file__).resolve().parent
OWN=HERE.parent/'historical_S_run1'
NAMES=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()+b'\n'


def rows(path):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            yield json.loads(line)


def verify_inputs(rules):
    if sha(OWN/'FROZEN_OWN.json')!=rules['own_S_freeze_sha256']:
        raise RuntimeError('own S anchor differs')
    freeze=json.loads((OWN/'FROZEN_OWN.json').read_text())
    for name,value in freeze['files'].items():
        p=Path(name)
        if p.is_absolute() or '..' in p.parts or name not in {str(f.relative_to(OWN)) for f in OWN.rglob('*') if f.is_file()}:
            raise RuntimeError('unsafe/missing own frozen path')
        if sha(OWN/p)!=value:
            raise RuntimeError('own S file differs: '+name)
    num=HERE.parent/'num'
    if sha(num/'FROZEN_NUM_SYNTHETIC.json')!=rules['own_NUM_freeze_sha256']:
        raise RuntimeError('NUM anchor differs')
    seal=json.loads((num/'FROZEN_NUM_SYNTHETIC.json').read_text())
    for name,value in seal['files'].items():
        if sha(num/name)!=value:
            raise RuntimeError('NUM changed after freeze')
    return freeze


def run():
    rules=json.loads((HERE/'INVENTORY_RULES.json').read_text())
    output=HERE/'own_inventory1'
    if output.exists():
        raise RuntimeError('never overwrite inventory')
    freeze=verify_inputs(rules)
    output.mkdir()
    (output/'RULES_SHA.txt').write_text(sha(HERE/'INVENTORY_RULES.json')+'\n')
    records=[];available=set();expected=set();issued=0;bindings=[];parameters=0
    for name,value in sorted(freeze['files'].items()):
        records.append(dict(kind='old_file',key=[name],old_sha256=value,status='STORED'))
    blocks=sorted(OWN.glob('*/BLOCK_MANIFEST_*.json'))
    if len(blocks)!=18:
        raise RuntimeError('block composition changed')
    for manifest_path in blocks:
        branch=manifest_path.parent.name
        manifest=json.loads(manifest_path.read_text())
        block=manifest_path.stem.split('_')[-1]
        suffix=f'_{branch}_{block}.jsonl.gz'
        by_day={}
        for row in rows(manifest_path.parent/('issuance'+suffix)):
            issued+=1
            if row['branch']!=branch or row['block']!=block or not manifest['cut']<=row['s']<manifest['stop']:
                raise RuntimeError('own issuance key/date differs')
            by_day.setdefault(row['s'],[]).append(row)
        for s,day in by_day.items():
            if [r['ticker'] for r in day]!=NAMES:
                raise RuntimeError('own day names/order differs')
            readiness={p:day[0]['ready_S'] if p in ['S','SM','SF','SG'] else day[0]['ready_U'] if p in ['U','UP','UV','UC'] else day[0]['ready_D'] for p in rules['certificate_policy_order']}
            for policy,ready in readiness.items():
                if ready:
                    expected.add((branch,block,s,policy))
            if any(readiness.values()):
                inputs=[[r['ticker'],r['B'],r['X'],r['mu_old']] for r in day if r['B']!=r['X']]
                bindings.append(dict(branch=branch,block=block,s=s,
                    new_PREP_A_sha256=hashlib.sha256(canonical(inputs)).hexdigest(),
                    active=len(inputs),status='NEW_BINDING_NOT_OLD_SHA'))
        source=manifest_path.parent/('geometry'+suffix)
        for row in rows(source):
            key=(branch,block,row['s'],row['policy'])
            if key in available:
                raise RuntimeError('duplicate old certificate key')
            available.add(key)
            records.append(dict(kind='certificate',key=list(key),old_sha256=row['sha256'],
                source=str(source.relative_to(OWN)),status='STORED_INTERNAL_CERTIFICATE_SHA'))
            records.append(dict(kind='score',key=list(key),old_sha256=None,
                source=str(source.relative_to(OWN)),status='NO_INDIVIDUAL_SHA_STORED'))
        source=manifest_path.parent/('parameters'+suffix)
        for row in rows(source):
            parameters+=1
            for model in ['coarse','S','M','F']:
                obj=row['coarse'] if model=='coarse' else row['loadings']
                precisions=list(obj['precisions'])
                for precision in precisions or [None]:
                    status='NO_INDIVIDUAL_SHA_STORED'
                    if model=='coarse' and row['coarse']['cold']:
                        status='NOT_APPLICABLE_COLD'
                    elif model!='coarse' and row['loadings']['n']==0:
                        status='NOT_APPLICABLE_EMPTY_TRAINING'
                    records.append(dict(kind='coefficient',key=[branch,block,row['cut'],row['ticker'],model,precision],
                        old_sha256=None,source=str(source.relative_to(OWN)),status=status))
    if expected!=available or issued!=37264 or len(available)!=22132:
        raise RuntimeError('old key composition does not match readiness')
    for name,values in [('OBJECTS.jsonl.gz',records),('A_BINDINGS.jsonl.gz',bindings)]:
        with (output/name).open('xb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
                for record in values:
                    stream.write(canonical(record))
    unique={r['new_PREP_A_sha256'] for r in bindings}
    summary=dict(status='PASS_OWN_METADATA_INVENTORY',blocks=18,issuance_keys=issued,
        certificate_keys=len(available),parameter_rows=parameters,old_files=len(freeze['files']),
        registry_rows=len(records),ready_dates=len(bindings),unique_A=len(unique),
        repeated_A_dates=len(bindings)-len(unique),old_score_SHA_stored=0,
        old_coefficient_SHA_stored=0,history_replayed=False,E_openings=0)
    (output/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    (output/'FREEZE.json').write_text(json.dumps(dict(status='OWN_PREP_INVENTORY_SEALED',
        files={p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}),indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    run()
