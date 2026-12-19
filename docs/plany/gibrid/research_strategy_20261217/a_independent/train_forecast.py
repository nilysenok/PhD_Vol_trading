"""Independent all13 trained-law/all54 forecasts; no Y or solver calls."""
import argparse
from datetime import date
import json
from pathlib import Path
import numpy as np
from . import train_forecast_io as io
from .train_allcuts import store
from .train_forecast_core import block,compare
from .train_source import prepare,NAMES


def end_day(label):
    year=int(label[:4])
    if 'Q' not in label:return np.datetime64(f'{year}-12-31','D')
    q=int(label[-1]);return np.datetime64(date(year+q//4,(q%4)*3+1,1),'D')-1


def state_compare(actual,expected):
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('independent state shape/finite')
    difference=float(np.max(abs(actual-expected),initial=0))
    return dict(passed=difference<=1e-11,max_abs=difference)


def run(args):
    binding,training,fit,issued,models,own,links,packets=io.snapshot(args)
    fixed_only=getattr(args,'fixed_theta_only',False) is True
    version=getattr(args,'numerical_version','POLISH1')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    store(out/'RUN_INTENT.json',dict(scope='INDEPENDENT_ALL54_FIXED_THETA_ONLY' if fixed_only else 'INDEPENDENT_ALL13_TRAIN_AND_ALL54_FORECAST_COMPARISON',files=binding,
          train_receipt_sha256=None if fixed_only else args.train_sha256,fit_receipt_sha256=args.fit_sha256,
          forecast_receipt_sha256=args.forecast_sha256,current_Y_reads=0,quality=False,final=False,numerical_version=version))
    reports=[]
    try:
        from .train_forecast_source import load
        from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers import native_metadata
        frame=load(True);prefixes={}
        for row in links:
            tag,label,key=row['tag'],row['block'],row['prefix_key'];cut=row['cut']
            if key not in prefixes:
                prefix=prepare(frame,np.datetime64(cut,'D'))
                if prefix.status!='READY' or prefix.past_digest!=models[key]['prefix']['past_digest']:
                    raise ValueError('independent FIT prefix source changed')
                if not fixed_only:
                    np.testing.assert_array_equal(prefix.location,own[key]['location'])
                    np.testing.assert_array_equal(prefix.pi,own[key]['pi'])
                np.testing.assert_allclose(prefix.location,models[key]['result']['location'],rtol=2e-15,atol=2e-15)
                np.testing.assert_array_equal(prefix.counts,models[key]['prefix']['counts'])
                np.testing.assert_allclose(prefix.pi,models[key]['prefix']['pi'],rtol=2e-15,atol=2e-15)
                prefixes[key]=prefix
            prefix=prefixes[key];civil=np.arange(np.datetime64(cut,'D'),end_day(label)+np.timedelta64(1,'D'))
            packet=io.decode(packets['civil/'+tag+'_'+label+'.npz'],
                  ('s','names','rules','forecasts','state_mean','state_covariance','cut','end','prefix_key','fitted','tail_days','log_absolute_tail_bound','log_relative_tail_bound'))
            np.testing.assert_array_equal(packet['s'],civil);np.testing.assert_array_equal(packet['names'],NAMES)
            np.testing.assert_array_equal(packet['rules'],('DYN842_D','DYN842_J'))
            if (str(packet['prefix_key'])!=key or int(packet['cut'].astype(int))!=cut
                    or packet['end']!=end_day(label) or not bool(packet['fitted'])):raise ValueError('civil metadata/fitted binding')
            for field in ('log_absolute_tail_bound','log_relative_tail_bound'):
                bound=packet[field]
                if bound.shape!=(2,len(civil),17,3) or np.isnan(bound).any() or (bound>np.log(1e-13)).any():
                    raise ValueError('primary certified tail bounds')
            if packet['tail_days'].shape!=(2,len(civil)) or (packet['tail_days']<=0).any() or (packet['tail_days']>10000).any():
                raise ValueError('primary tail day cap')
            # prepare reads values only for raw dates < last civil origin; current/future rows never enter STATE9.
            live=prepare(frame,civil[-1])
            if live.status!='READY':raise ValueError('independent STATE9 source domain failure')
            updates=tuple(batch for batch in live.batches if batch[0]>=cut)
            primary=block(models[key]['result'],prefix.location,prefix.pi,prefix.batches,updates,civil)
            learned=None if fixed_only else block(own[key]['result'],prefix.location,prefix.pi,prefix.batches,updates,civil)
            fixed=compare(primary['forecasts'],packet['forecasts'])
            trained=None if fixed_only else compare(learned['forecasts'],packet['forecasts'])
            means=state_compare(primary['state_mean'].transpose(1,0,2),packet['state_mean'])
            covariance=state_compare(primary['state_covariance'].transpose(1,0,2,3),packet['state_covariance'])
            projection=[]
            for hi,h in enumerate((1,5,22)):
                delivery=f'{tag}_{label}_{h}';n=io.decode(packets[delivery],('s','names','rules','h','forecasts','prefix_key'))
                known=native_metadata(delivery,root_read_allowed=True)
                np.testing.assert_array_equal(n['s'],known.s);np.testing.assert_array_equal(n['names'],NAMES)
                np.testing.assert_array_equal(n['rules'],('DYN842_D','DYN842_J'))
                if int(n['h'])!=h or str(n['prefix_key'])!=key:raise ValueError('native horizon/fit binding')
                at=civil.searchsorted(n['s'])
                if (at>=len(civil)).any() or not np.array_equal(civil[at],n['s']):raise ValueError('native civil projection')
                np.testing.assert_array_equal(packet['forecasts'][:,:,:,hi][:,at,:],n['forecasts'])
                projection.append(dict(key=delivery,rows=len(at),fixed=compare(primary['forecasts'][:,:,:,hi][:,at,:],n['forecasts']),
                      trained=None if fixed_only else compare(learned['forecasts'][:,:,:,hi][:,at,:],n['forecasts'])))
            counters=[dict(origin=str(s),last_state_day=str(s-np.timedelta64(1,'D')),
                  raw_keys_seen=sum(record[0]<int(s.astype(int)) for record in live.keys),
                  positive_seen=sum(len(ids) for d,ids,_ in live.batches if d<int(s.astype(int)))) for s in civil]
            passed=(fixed['passed'] and (fixed_only or trained['passed']) and means['passed'] and covariance['passed']
                    and all(p['fixed']['passed'] and (fixed_only or p['trained']['passed']) for p in projection))
            report=dict(tag=tag,block=label,prefix_key=key,old_prefix_key=row['old_prefix_key'],cut=cut,
                  passed=passed,civil_rows=len(civil),fixed_theta=fixed,independently_trained=trained,
                  own_selected=None if fixed_only else own[key]['result']['selected'],primary_selected=models[key]['result']['selected'],
                  state_mean=means,state_covariance=covariance,native=projection,counters=counters)
            store(out/(tag+'_'+label+'.json'),report);reports.append(report)
            print('INDEPENDENT_FORECAST',tag,label,'PASS' if passed else 'FAIL',trained,flush=True)
            if not passed:
                store(out/'STOP.json',dict(status='FIRST_STRICT_FORECAST_COMPARISON_FAILED',report=report,quality=False));return 1
        keys=sorted(models);deliveries=sorted(issued['files'])
        if len(reports)!=18 or len(keys)!=13 or len(deliveries)!=54:raise ValueError('complete independent forecast scope')
        proof=dict(passed=True,fit_receipt_sha256=args.fit_sha256,forecast_receipt_sha256=args.forecast_sha256,
              prefix_keys=keys,delivery_keys=deliveries,independent_training_performed=not fixed_only,training_receipt_sha256=None if fixed_only else args.train_sha256,
              old_training_prefix_keys=[] if fixed_only else sorted(training['prefixes']),scope='DEV2016_2018_FIXED_THETA_FORECAST_ONLY' if fixed_only else 'DEV2016_2018_TRAIN_AND_FORECAST_ONLY',
              full_prediction_comparison_passed=not fixed_only,fixed_theta_filter_and_forecast_passed=True,
              forecast_absolute_and_relative_tolerance=1e-11,state_absolute_tolerance=1e-11,
              source_scope='date/ticker/rv 2014-06-09..<2019-01-01; STATE9 raw date<origin',
              current_Y_reads=0,quality=False,final_admission=False,source_model_admission=False,numerical_version=version)
        if not fixed_only:store(out/'TRAIN_VALIDATION.json',proof)
        store(out/'FORECAST_VALIDATION.json',proof)
        return 0
    except BaseException as error:
        store(out/'STOP.json',dict(status='FIRST_FORECAST_CHECKER_FAILURE',reason=str(error),kind=type(error).__name__,completed_scopes=len(reports)))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root-authorized',action='store_true');p.add_argument('--out');p.add_argument('--fixed-theta-only',action='store_true')
    p.add_argument('--numerical-version',choices=('POLISH1','POLISH2'),default='POLISH1')
    p.add_argument('--numerical-config');p.add_argument('--numerical-config-sha256')
    for key in ('train-receipt','train-sha256','fit-receipt','fit-sha256','forecast-receipt','forecast-sha256'):p.add_argument('--'+key)
    a=p.parse_args()
    if not a.root_authorized:print('DEFAULT DENY: all13 TRAIN/all54 forecast preparation only')
    elif any(getattr(a,k) is None for k in (('out','fit_receipt','fit_sha256','forecast_receipt','forecast_sha256') if a.fixed_theta_only else ('out','train_receipt','train_sha256','fit_receipt','fit_sha256','forecast_receipt','forecast_sha256'))):
        p.error('explicit immutable artifacts and fresh out required')
    elif a.numerical_version=='POLISH2' and (a.numerical_config is None or a.numerical_config_sha256 is None):
        p.error('POLISH2 requires exact committed numerical config and SHA')
    else:raise SystemExit(run(a))
