"""Post-own-freeze format tables only; never computes new losses."""
import gzip,json
from source18 import permit,HERE
from timeline import blocks
from storage18 import write,checksum


def load(p):
    with gzip.open(p,'rt')as f:return [json.loads(line)for line in f]


def run():
    permit();root=HERE/'own'
    if not(root/'LOCK.jsonl.gz').exists():raise PermissionError('all18 freeze first')
    seal=load(root/'FORECAST_SEAL.jsonl.gz')
    forecasts=[r for r in seal if r['rule']not in ('B','XP','T')]
    anchors=[r for r in seal if r['rule']in ('B','XP','T')]
    if len(forecasts)!=216 or len(anchors)!=54:raise AssertionError('registered frozen counts')
    write(HERE/'FROZEN_FORECAST216.jsonl.gz',forecasts);write(HERE/'FROZEN_SOURCE54.jsonl.gz',anchors)
    coefficients=[];checked=0
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,cut,stop in blocks(y):
            tag=branch+'_'+block
            fits=load(root/(tag+'_fits.jsonl.gz'))
            for row in fits:
                coefficients.append(dict(branch=branch,block=block,h=22,ticker=row['ticker'],cut=cut,
                    coefficient_sha256=row['coefficient_sha256'],**row['coefficients']))
            for r in load(root/(tag+'_predictions.jsonl.gz')):
                a=r['answer']
                if not a['ready_T']:
                    if any(a[k]is not None for k in ('z','z_next','zhat','eta','eta_zero','z_equals_next')):raise AssertionError('not_ready_T NA')
                elif not a['ready_meta']:
                    if a['z']is None or a['z_next']is None or any(a[k]is not None for k in ('zhat','eta','eta_zero')):raise AssertionError('cold meta NA')
                if a['active']and not a['identity_checked']:raise AssertionError('active identity')
                if any(a[k][i]<=0 for k in ('S','C')for i in range(4)):raise AssertionError('positive actions')
                checked+=1
    if len(coefficients)!=306:raise AssertionError('registered coefficients')
    write(HERE/'COEFFICIENTS_INITIAL.jsonl.gz',coefficients)
    write(HERE/'OUTPUT_SCHEMA_CHECK_INITIAL.jsonl.gz',[dict(queries=checked,coefficients=306,forecast_vectors=216,source_vectors=54,status='PASS',new_losses=0)])
    print('OWN_R18_SUPPLEMENT_PASS',checked,'queries',flush=True)

if __name__=='__main__':run()
