"""Post-freeze observability supplement, no forecast replay or loss evaluation."""
import gzip,json
from collections import defaultdict
from fractions import Fraction as Q
from source18 import permit,HERE,read_before
from timeline import blocks
from composition import snapshot,NAMES
from prepare18 import histories
from storage18 import write


def run():
    permit();root=HERE/'own'
    if not(root/'LOCK.jsonl.gz').exists():raise PermissionError('all18 freeze first')
    output=[];codes=[]
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,cut,stop in blocks(y):
            with gzip.open(root/(branch+'_'+block+'_predictions.jsonl.gz'),'rt')as f:rr=[json.loads(line)for line in f]
            grouped=defaultdict(list)
            for r in rr:grouped[r['s']].append(r)
            for s,rows in grouped.items():
                # Probe actual preceding source dates only; do not infer a nearest full group.
                past=histories(read_before(s))
                reference=snapshot(past,s,min(grouped),params_ready=rows[0]['ready_T'])
                # If T is not ready the d field is intentionally NA, last_u still actual.
                if reference['ready_T']!=rows[0]['ready_T']:raise AssertionError('trace source readiness')
                for r in rows:
                    n=r['ticker'];a=r['answer'];eta=Q(a['eta'])if a['eta']is not None else None
                    if reference['ready_T']and Q(a['z'])!=Q.from_float(reference['z'][n]):raise AssertionError('trace z')
                    output.append(dict(branch=branch,block=block,h=22,ticker=n,s=s,last_source_d=reference['d'],
                        **{'u_'+key:v for key,v in reference['last_u'].items()},
                        raw_sum=reference['raw_sum'],rounded_sum=reference['rounded_sum'],round_error_sum=reference.get('round_error_sum')))
                    reason='not_ready_T'if not a['ready_T']else'cold_n_lt22'if not a['ready_meta']else''
                    codes.append(dict(branch=branch,block=block,h=22,ticker=n,s=s,ready_T=a['ready_T'],ready_meta=a['ready_meta'],
                        active=a['active'],identity_checked=a['identity_checked'],eta_sign=(eta>0)-(eta<0)if eta is not None else None,
                        eta_zero=a['eta_zero'],z_equals_next=a['z_equals_next'],eta_na_reason=reason,
                        **{'code'+kind+'_'+m:a['codes'][i]for kind in ('S',)for i,m in enumerate(('R','J','E','L'))}))
    write(HERE/'SOURCE_TRACE_INITIAL.jsonl.gz',output);write(HERE/'CODES_INITIAL.jsonl.gz',codes)
    print('OWN_R18_SOURCE_TRACE_PASS',len(output),flush=True)

if __name__=='__main__':run()
