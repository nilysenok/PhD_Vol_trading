"""Independent date-contract as-of check, invented rows only; no actual mode."""
from datetime import date


def reference(rows,origin,conservative):
    day=date.fromisoformat(origin);eligible=[]
    for row in rows:
        if not row['available_from'] or row['receipt'] in ('','NaT'):continue
        receipt=date.fromisoformat(row['receipt']);available=date.fromisoformat(row['available_from'])
        if receipt>=day:continue
        if available>day or (conservative and available==day):continue
        eligible.append(row)
    empty=dict(status='NO_AVAILABLE_STATE',alarm=0,attempt='',m='',log_e='',receipt='',available_from='',last_valid_m='',last_valid_log_e='')
    if not eligible:return empty
    latest=sorted(eligible,key=lambda row:int(row['attempt']))[-1]
    valid=[r for r in eligible if r['status']=='VALID' and r['checked']=='1']
    previous=sorted(valid,key=lambda row:int(row['attempt']))[-1] if valid else {}
    result={k:latest[k] for k in ('status','attempt','m','log_e','receipt','available_from')}
    result.update(alarm=int(latest['alarm']) if latest['status']=='VALID' else 0,last_valid_m=previous.get('m',''),last_valid_log_e=previous.get('log_e',''))
    return result


def main():
    from .receipt834_diagnostic import state
    a=dict(attempt='1',receipt='2018-01-02',available_from='2018-01-03',status='VALID',checked='1',m='1.2',log_e='10',alarm='1')
    b=dict(a,attempt='2',receipt='2018-01-04',available_from='2018-01-05',m='.9',log_e='.1',alarm='0')
    terminal=dict(a,attempt='3',receipt='2018-01-06',available_from='2018-01-07',status='KILLED_RAW',checked='0',m='',log_e='-inf')
    future=dict(a,attempt='4',receipt='2018-01-08',available_from='2018-01-08')
    pending=dict(a,attempt='5',receipt='NaT',available_from='',status='PENDING',checked='0',m='',log_e='')
    for rows in ([a,b,terminal,future,pending],[],[a]):
        for origin in ('2018-01-02','2018-01-03','2018-01-05','2018-01-07','2018-01-08'):
            for conservative in (False,True):assert state(rows,origin,conservative)==reference(rows,origin,conservative)
    assert state([a,b],'2018-01-05')['alarm']==0  # No sticky alarm or maximum capital.
    assert state([a,b,terminal],'2018-01-07')['status']=='KILLED_RAW'
    assert state([a,b,terminal],'2018-01-07')['last_valid_m']=='.9'
    censored=dict(terminal,status='CENSORED_AUDIT',log_e='')
    assert state([a,b,censored],'2018-01-07')['status']=='CENSORED_AUDIT'
    assert state([a,b,censored],'2018-01-07')['alarm']==0
    separate={start:state(rows,'2018-01-05') for start,rows in ((2015,[a]),(2016,[b]))}
    assert separate[2015]['alarm']==1 and separate[2016]['alarm']==0
    print('PASS independent date-asof/receipt-strict/09boundary/bothviews/terminal/stale/nonsticky/separate-start; actual0')


def actual():
    import csv,json,subprocess
    from pathlib import Path
    from hashlib import sha256
    from math import fsum,isclose
    here=Path(__file__).parent;root=here.parent;repo=root.parents[2]
    if subprocess.check_output(['git','show','HEAD:'+str(Path(__file__).relative_to(repo))],cwd=repo)!=Path(__file__).read_bytes():raise ValueError('FREEZE_CHECKER_BEFORE_ACTUAL')
    pins={'early_834/cohorts.csv':'1c321c1d04938d2fcd9bb50df5f89faa3df1fd4738f08f5a44b9fd0e3073c038',
          'early_834/statistics.csv':'e09b9b0247be401358712f713fde3541c7acbb0e4710967434409e021dc0a96e',
          'deep_841/diagnostics/DEEP_RECEIPT.json':'d40f5228a179e29f9b548f1490a4a9b9cc6c94aef65c613cd525dc29d5a12d91',
          'research_strategy_20261217/receipt834_output/RECEIPT.json':'e6990e1b95b4d60aab48bd5822cf282a95f45a585c839c58dbdc2b3176364838'}
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    for path,sha in pins.items():assert digest(root/path)==sha
    outer=json.loads((root/'deep_841/diagnostics/DEEP_RECEIPT.json').read_text());out=here/'receipt834_output'
    receipt=json.loads((out/'RECEIPT.json').read_text());keys=[f'{tag}_{year}_{h}' for tag,year in [('full',2016),('T2019',2018)] for h in (1,5,22)]
    for key in keys:assert digest(root/'deep_841/diagnostics'/(key+'.npz'))==outer['outputs_sha256'][key+'.npz']
    for name,sha in receipt['outputs'].items():assert digest(out/name)==sha
    with (root/'early_834/statistics.csv').open() as f:stats=list(csv.DictReader(f))
    with (root/'early_834/cohorts.csv').open() as f:cohorts=list(csv.DictReader(f))
    key=lambda r:tuple(r[k] for k in ('branch','start','h','attempt'));index={key(r):r for r in cohorts}
    assert len(index)==len(stats)==len(cohorts) and {key(r) for r in stats}==set(index)
    for row in stats:
        for field in ('origin','receipt','available_from','status'):assert row[field]==index[key(row)][field]
    assert len({tuple(r[k] for k in ('branch','start','h')) for r in stats})==18
    from ..review_841.architecture_deep_io import decode
    def compare(row,expected):
        assert set(row)==set(expected)
        for name,value in expected.items():
            if isinstance(value,float):assert isclose(float(row[name]),value,abs_tol=1e-11,rel_tol=0),name
            else:assert row[name]==str(value),name
    summaries=[];count=0;alarms=0
    with (out/'daily.csv').open() as f:
        daily=iter(csv.DictReader(f))
        for packet in keys:
            tag,year,h=packet.split('_');data=decode(root/'deep_841/diagnostics'/(packet+'.npz'))
            for start in ((2015,2016) if tag=='full' else (2015,2016,2017,2018)):
                rows=[r for r in stats if r['branch']==tag and r['start']==str(start) and r['h']==h]
                for conservative,view in enumerate(('AS_ISSUED_DATE_CONTRACT','CONSERVATIVE_UNSPECIFIED_RELEASE_TIME')):
                    fixed=[]
                    for t,origin in enumerate(data['origin']):
                        status=reference(rows,str(origin),bool(conservative));mask=data['original_mask'][t]
                        base=dict(key=packet,start=start,view=view,origin=str(origin),**status,audit_only_terminal=status['status']=='CENSORED_AUDIT',original_weight=fsum(data['original_weights'][t][mask]))
                        for label,record in data['contrasts'].items():
                            expected=dict(base,contrast=label,**{name:fsum(record['cells'][name][t][mask]) for name in ('gain','linear_gain','convex_cost')})
                            compare(next(daily),expected);fixed.append(expected);count+=1;alarms+=expected['alarm']
                    for label in data['contrasts']:
                        selected=[r for r in fixed if r['contrast']==label];states=sorted({r['status'] for r in selected})
                        summaries.append(dict(key=packet,start=start,view=view,contrast=label,origins=len(selected),archive_terminal_status=max(rows,key=lambda r:int(r['attempt']))['status'],archive_terminal_is_audit_metadata_only=True,
                            no_state_origins=sum(r['status']=='NO_AVAILABLE_STATE' for r in selected),no_state_weight=fsum(r['original_weight'] for r in selected if r['status']=='NO_AVAILABLE_STATE'),available_weight=fsum(r['original_weight'] for r in selected if r['status']!='NO_AVAILABLE_STATE'),
                            status_counts=json.dumps({s:sum(r['status']==s for r in selected) for s in states},sort_keys=True),last_status=selected[-1]['status'],last_valid_m=selected[-1]['last_valid_m'],last_valid_log_e=selected[-1]['last_valid_log_e'],
                            alarm_origins=sum(r['alarm'] for r in selected),alarm_weight=fsum(r['original_weight']*r['alarm'] for r in selected),**{name:fsum(r[name] for r in selected) for name in ('gain','linear_gain','convex_cost')}))
        assert next(daily,None) is None
    with (out/'summary.csv').open() as f:
        actual_rows=list(csv.DictReader(f));assert len(actual_rows)==len(summaries)
        for row,expected in zip(actual_rows,summaries):compare(row,expected)
    assert count==receipt['daily_rows']==63840 and len(summaries)==receipt['summary_rows']==252
    proof=dict(passed=True,keys=6,processes=18,views=2,daily_rows=count,summary_rows=len(summaries),all_alarms_zero=alarms==0,asof_receipt_strict=True,terminal_stale_preserved=True,no_best_start_selection=True,original_M17_totals=True,new_fits=0,new_forecasts=0,new_thresholds=0,p_values=0,final_reads=0,input_pins=pins)
    with (here/'RECEIPT834_ACTUAL_ACK.json').open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
    print('PASS independent actual834→841 6/18/2views/63840daily/252summary; alarms=',alarms)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--actual-root-authorized',action='store_true');args=parser.parse_args()
    actual() if args.actual_root_authorized else main()
