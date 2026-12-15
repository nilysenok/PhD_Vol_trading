"""Validate already sealed own exports, never creates a new predictive score."""
from fractions import Fraction as Q
from collections import Counter,defaultdict
from registry import keys
from source18 import HERE
from read_own18 import load
from storage18 import write,checksum
from eval_guard18 import require

FIELDS={'loss':('m17','day','within','mse','mae','rmse'),
 'source_reference':('m17','day','within','mse','mae','rmse'),
 'contrast':('D','P','J_cov','within','gain','harm','up_gain','up_harm','down_gain','down_harm','max_date_share'),
 'name':('D','P','J_cov','within_gain','mean_gain','eligible_gain'),
 'mean_diag':('MSE_Y','MSE_q','MSE_D','bias_Y','bias_q','bias_D'),
 'feature_diag':('MSE_pred','MSE_const','gain','residual_mse','zero_mass','R2'),
 'price_diag':('meanDhat','MSE_price','bias_price','sum_d2','changed_mass'),
 'action_interaction':('D',),'stability':('without_max',),'fit':()}


def interval(r,k):return Q(r[k+'_lo']),Q(r[k+'_hi'])
def overlap(a,b):return max(a[0],b[0])<=min(a[1],b[1])


def validate(records):
    seen={tuple(r[k]for k in ('branch','block','h','kind','rule','ticker','estimate'))for r in records}
    if len(records)!=1728 or seen!=set(keys()):raise AssertionError('registered unique1728 keys')
    if sum(r['attempts']for r in records)!=144 or sum(r['repeat']for r in records)!=36:raise AssertionError('144 attempts/36 replay')
    status=Counter();certs=0
    for r in records:
        for k in FIELDS[r['kind']]:
            if k+'_status'not in r:raise AssertionError(('missing metric certificate',r['kind'],k))
        for field,value in r.items():
            if not field.endswith('_status')or value not in ('exact','interval','NA'):continue
            k=field[:-7];status[value]+=1
            if value=='NA':
                if any(r.get(k+s)is not None for s in ('','_lo','_hi'))or not r.get(k+'_reason'):raise AssertionError('NA contract')
                continue
            lo,hi=interval(r,k);point=Q(r[k]);certs+=1
            if not lo<=point<=hi or point!=(lo+hi)/2:raise AssertionError('exact midpoint/enclosure')
            if(value=='exact')!=(lo==hi):raise AssertionError('exact contract')
        if r['kind']=='contrast':
            d,p,j=(interval(r,k)for k in ('D','P','J_cov'))
            if not overlap(d,(p[0]+j[0],p[1]+j[1])):raise AssertionError('D=P+J export')
            g,h=interval(r,'gain'),interval(r,'harm')
            if not overlap(d,(g[0]-h[1],g[1]-h[0])):raise AssertionError('gain/harm export')
    for branch,y in [('E2016',2016),('E2018',2018)]:
        outer=[r for r in records if r['branch']==branch and r['block']==str(y)]
        for rule in {r['rule']for r in outer if r['kind']=='contrast'}:
            total=next(r for r in outer if r['kind']=='contrast'and r['rule']==rule)
            names=[r for r in outer if r['kind']=='name'and r['rule']==rule]
            for k,source in [('D','D'),('within_gain','within')]:
                lows,highs=zip(*(interval(r,k)for r in names))
                if not overlap((sum(lows),sum(highs)),interval(total,source)):raise AssertionError('name sum '+k)
    return dict(status='PASS',rows=1728,attempts=144,replay=36,certificates=certs,certificate_statuses=dict(status))


def run():
    require();root=HERE/'own_eval'
    if not(root/'SCORED.jsonl.gz').exists():raise PermissionError('own complete1728 seal first')
    records=load(root/'R18_EARLY_LEDGER.jsonl.gz');result=validate(records)
    decisions=load(root/'decision.jsonl.gz');verdict=load(root/'verdict.jsonl.gz');dates=load(root/'dates.jsonl.gz')
    if len(decisions)!=18 or len(verdict)!=3:raise AssertionError('18 decisions/3 verdicts')
    streams={(r['branch'],r['block'],r['menu'],r['comparison'])for r in dates}
    if len(streams)!=24:raise AssertionError('24 outer date streams')
    result.update(date_streams=24,ledger_sha256=checksum(root/'R18_EARLY_LEDGER.jsonl.gz'),forecast_seal_sha256=checksum(HERE/'own/FORECAST_SEAL.jsonl.gz'))
    write(HERE/'EVALUATE_VALIDATION_INITIAL.jsonl.gz',[result])
    print('OWN_R18_EXPORT_VALIDATION_PASS',result,flush=True)

if __name__=='__main__':run()
