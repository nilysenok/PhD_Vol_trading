"""Bounded failed-TRAIN-prefix diagnostic only; no optimizer or heldout decoding."""
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[4]
FAILED=REPO/'docs/plany/gibrid/early_842_fit/fits/34f60ccac3b26b6746b8c9297a2b8acda1b8e9e58341ec8fe9459b7fc1d2b1e9.json'
OUT=Path(__file__).parent/'precision842_diagnostic.json'


def opaque(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def failed_prefix():
    from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.frame import SourceFrame
    from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.prefix import build
    config_path=REPO/'docs/plany/gibrid/prospective_842/CONFIG842.json'
    config=json.loads(config_path.read_text());saved=json.loads(FAILED.read_text())
    if opaque(config_path)!=saved['config_sha256']:raise ValueError('FAILED_CONFIG_CHANGED')
    path=REPO/'models_v2/gl3v/gibrid/dynamic_joint_a/adapter842/SOURCE_CONTRACT.json'
    if opaque(path)!=config['runtime_sha256'][str(path.relative_to(REPO))]:raise ValueError('SOURCE_CONTRACT_CHANGED')
    contract=json.loads(path.read_text());raw=Path(contract['source_path']);cut=np.datetime64(saved['prefix']['cut'],'D')
    if opaque(raw)!=contract['source_file_sha256']:raise ValueError('RAW95321_CHANGED')
    import pandas as pd
    import pyarrow.parquet as pq
    frame=pq.read_table(raw,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-06-09')),
                        ('date','<',pd.Timestamp(str(cut)))]).to_pandas()
    if opaque(raw)!=contract['source_file_sha256']:raise ValueError('RAW_CHANGED_DURING_PAST_READ')
    prefix=build(SourceFrame(frame,'2016-12-31'),cut,saved['config_sha256'],saved['code_digest'])
    if prefix.past_digest!=saved['prefix']['past_digest'] or prefix.cache_key!=saved['prefix_key']:
        raise ValueError('EXACT_FAILED_PAST_PREFIX_REQUIRED')
    np.testing.assert_array_equal(prefix.location,saved['result']['location'])
    return prefix,saved,config


def run():
    if OUT.exists():raise ValueError('PRESERVE_ONE_DIAGNOSTIC')
    from models_v2.gl3v.gibrid.dynamic_joint_a.innovation_adjoint import evaluate
    from models_v2.gl3v.gibrid.dynamic_joint_a.objective_delta import anchor,difference
    prefix,saved,config=failed_prefix();theta=np.array(saved['result']['diagonal']['theta'])
    a=evaluate(theta,prefix.location,prefix.prepared,config['tau']);base=anchor(theta,prefix.location,prefix.prepared,config['tau'])
    g=a['gradient'].copy();g[17:35]=0.;squared=math.fsum(float(v*v) for v in g)
    rows=[]
    for scale in (1e-3,1e-4,1e-5,1e-6):
        trial=theta-scale*g;next_value=evaluate(trial,prefix.location,prefix.prepared,config['tau'])
        rows.append(dict(scale=scale,predicted_linear=-scale*squared,
            rounded_total_difference=next_value['J']-a['J'],stable_termwise_difference=difference(trial,base),
            original_gradient_inf=float(abs(next_value['gradient']).max())))
    jac=math.fsum(batch.jacobian for batch in prefix.prepared.batches)
    report=dict(scope='FAILED_2015Q1_TRAIN_ONLY_DIAGNOSTIC_NO_OPTIMIZER',failed_file_sha256=opaque(FAILED),
        past_digest=prefix.past_digest,prefix_key=prefix.cache_key,source_columns=['ticker','date','rv'],
        source_filter=['date>=2014-06-09','date<2015-01-01'],observations=prefix.prepared.observation_count,
        J=a['J'],J_ulp=math.ulp(a['J']),J_without_jacobian=a['J']-jac,J_without_jacobian_ulp=math.ulp(a['J']-jac),
        gradient_inf=float(abs(a['gradient']).max()),gradient_squared_norm=squared,probes=rows,
        optimizer_rerun=False,heldout_reads=0,native_payload_reads=0,threshold_or_tau_changed=False)
    with OUT.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':run()
