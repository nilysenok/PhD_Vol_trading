"""One fixed, root-run DEV receipt diagnostic; default synthetic only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).parent;ROOT=HERE.parent;OUT=HERE/'receipt834_output'
PINS={
 'early_834/cohorts.csv':'1c321c1d04938d2fcd9bb50df5f89faa3df1fd4738f08f5a44b9fd0e3073c038',
 'early_834/statistics.csv':'e09b9b0247be401358712f713fde3541c7acbb0e4710967434409e021dc0a96e',
 'deep_834/FINAL_MANIFEST.json':'3d03fefdde0be26ed91247a5af756d28c15952d10a9c2f75a3fb150e59187ed4',
 'review_834/statistics_validation.json':'4c8aa2cca9705b8bfc43c9c686ad8e7cd600eb6ac91ecc4208a70d0bb64631f8',
 'review_834/support_validation.json':'aaeb61bd52abf258e89c1250ec12d56c942c608d380ac6f5225eed7323470b29',
 'deep_841/diagnostics/DEEP_RECEIPT.json':'d40f5228a179e29f9b548f1490a4a9b9cc6c94aef65c613cd525dc29d5a12d91'}
VIEWS=('AS_ISSUED_DATE_CONTRACT','CONSERVATIVE_UNSPECIFIED_RELEASE_TIME')


def digest(p):return sha256(p.read_bytes()).hexdigest()


def state(rows,origin,conservative=False):
    candidates=[r for r in rows if r['available_from'] and r['receipt'] not in ('','NaT')
        and r['receipt']<origin and (r['available_from']<origin if conservative else r['available_from']<=origin)]
    if not candidates:return dict(status='NO_AVAILABLE_STATE',alarm=0,attempt='',m='',log_e='',receipt='',available_from='',last_valid_m='',last_valid_log_e='')
    last=max(candidates,key=lambda r:int(r['attempt']))
    valid=[r for r in candidates if r['status']=='VALID' and r['checked']=='1']
    previous=max(valid,key=lambda r:int(r['attempt'])) if valid else {}
    result={k:last[k] for k in ('status','attempt','m','log_e','receipt','available_from')}
    result.update(alarm=int(last['alarm']) if last['status']=='VALID' else 0,
        last_valid_m=previous.get('m',''),last_valid_log_e=previous.get('log_e',''))
    return result


def toy():
    a=dict(attempt='1',receipt='2018-01-02',available_from='2018-01-03',status='VALID',checked='1',m='1.2',log_e='.1',alarm='0')
    b=dict(a,attempt='2',receipt='2018-01-04',available_from='2018-01-05',status='KILLED_RAW',checked='0',m='',log_e='-inf')
    assert state([a,b],'2018-01-02')['status']=='NO_AVAILABLE_STATE'
    assert state([a,b],'2018-01-03')['attempt']=='1'
    assert state([a,b],'2018-01-03',True)['status']=='NO_AVAILABLE_STATE'
    assert state([a,b],'2018-01-05')['status']=='KILLED_RAW'
    assert state([a,b],'2018-01-05')['last_valid_m']=='1.2'
    assert state([a,b],'2018-01-05',True)['status']=='VALID'
    print('PASS: receipt/current-day exclusion, both clocks, terminal not hidden, last-valid separate')


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run():
    repo=ROOT.parents[2]
    for p in (Path(__file__),HERE/'RECEIPT834_PLAN.md'):
        if subprocess.check_output(['git','show','HEAD:'+str(p.relative_to(repo))],cwd=repo)!=p.read_bytes():
            raise ValueError('COMMIT_REQUIRED_BEFORE_READ')
    if OUT.exists():raise ValueError('PRESERVE_PRIOR_OUTPUT')
    for p,h in PINS.items():
        if digest(ROOT/p)!=h:raise ValueError('INPUT_PIN_CHANGED:'+p)
    receipt=json.loads((ROOT/'deep_841/diagnostics/DEEP_RECEIPT.json').read_text())
    keys=[f'{tag}_{yr}_{h}' for tag,yr in [('full',2016),('T2019',2018)] for h in (1,5,22)]
    for key in keys:
        p=ROOT/'deep_841/diagnostics'/f'{key}.npz'
        if digest(p)!=receipt['outputs_sha256'][p.name]:raise ValueError('OUTER_PIN_CHANGED')
    OUT.mkdir();(OUT/'RUN_INTENT.json').write_text(json.dumps(dict(pins=PINS,keys=keys),indent=2))
    with (ROOT/'early_834/statistics.csv').open() as f:stats=list(csv.DictReader(f))
    with (ROOT/'early_834/cohorts.csv').open() as f:cohorts=list(csv.DictReader(f))
    if len(stats)!=len(cohorts):raise ValueError('COHORT_ROWS_DIFFER')
    rowkey=lambda r:tuple(r[k] for k in ('branch','start','h','attempt'))
    indexed={rowkey(r):r for r in cohorts}
    if len(indexed)!=len(cohorts) or len({rowkey(r) for r in stats})!=len(stats):raise ValueError('DUPLICATE_PROCESS_ROW')
    if set(indexed)!={rowkey(r) for r in stats}:raise ValueError('PROCESS_KEYS_DIFFER')
    for a in stats:
        b=indexed[rowkey(a)]
        for k in ('branch','start','h','attempt','origin','receipt','available_from','status'):
            if a[k]!=b[k]:raise ValueError('COHORT_CLOCK_DIFFERS')
        end='2016-12-31' if a['branch']=='full' else '2018-12-31' if a['branch']=='T2019' else ''
        if not end or a['origin']>end:raise ValueError('OUT_OF_DEV_DOMAIN')
    from ..deep_841.output import decode
    daily=[];summary=[]
    for key in keys:
        tag,yr,h=key.split('_');data=decode(ROOT/'deep_841/diagnostics'/f'{key}.npz')
        for start in ((2015,2016) if tag=='full' else (2015,2016,2017,2018)):
            process=[r for r in stats if r['branch']==tag and r['start']==str(start) and r['h']==h]
            for view in VIEWS:
                rows=[]
                for t,s in enumerate(data['origin']):
                    st=state(process,str(s),view==VIEWS[1]);ok=data['original_mask'][t]
                    base=dict(key=key,start=start,view=view,origin=str(s),**st,
                        audit_only_terminal=(st['status']=='CENSORED_AUDIT'),
                        original_weight=float(data['original_weights'][t][ok].sum()))
                    for label,c in data['contrasts'].items():
                        row=dict(base,contrast=label,**{k:float(c['cells'][k][t][ok].sum()) for k in ('gain','linear_gain','convex_cost')})
                        rows.append(row);daily.append(row)
                for label in data['contrasts']:
                    own=[r for r in rows if r['contrast']==label]
                    summary.append(dict(key=key,start=start,view=view,contrast=label,origins=len(own),
                        archive_terminal_status=max(process,key=lambda r:int(r['attempt']))['status'],
                        archive_terminal_is_audit_metadata_only=True,
                        no_state_origins=sum(r['status']=='NO_AVAILABLE_STATE' for r in own),
                        no_state_weight=sum(r['original_weight'] for r in own if r['status']=='NO_AVAILABLE_STATE'),
                        available_weight=sum(r['original_weight'] for r in own if r['status']!='NO_AVAILABLE_STATE'),
                        status_counts=json.dumps({s:sum(r['status']==s for r in own) for s in sorted({r['status'] for r in own})},sort_keys=True),
                        last_status=own[-1]['status'],last_valid_m=own[-1]['last_valid_m'],last_valid_log_e=own[-1]['last_valid_log_e'],
                        alarm_origins=sum(r['alarm'] for r in own),
                        alarm_weight=sum(r['original_weight']*r['alarm'] for r in own),
                        **{k:sum(r[k] for r in own) for k in ('gain','linear_gain','convex_cost')}))
    write_csv(OUT/'daily.csv',daily);write_csv(OUT/'summary.csv',summary)
    result=dict(passed=True,keys=keys,processes=18,views=list(VIEWS),daily_rows=len(daily),
        summary_rows=len(summary),extra_fits=0,new_forecasts=0,new_thresholds=0,p_values=0,
        source_model_admission=False,final_reads=0,
        outputs={p.name:digest(p) for p in sorted(OUT.glob('*.csv'))})
    (OUT/'RECEIPT.json').write_text(json.dumps(result,indent=2)+'\n');print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',action='store_true');a=p.parse_args()
    run() if a.release else toy()
