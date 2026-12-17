"""Root-only MODEL_ONLY read of existing polished2018 theta/covariance; no quality."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3];DOCS=HERE.parent
FIT=DOCS/'early_842_fit_polish1';FORECAST=DOCS/'early_842_forecasts_polish1'
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')


def digest(path):
    h=sha256()
    with path.open('rb') as stream:
        for value in iter(lambda:stream.read(1024*1024),b''):h.update(value)
    return h.hexdigest()


def checked(path,expected):
    if digest(path)!=expected:raise ValueError('MODEL_BOUND_INPUT_SHA:'+str(path))


def run(fit_receipt_sha,forecast_receipt_sha,authorized=False):
    if authorized is not True:raise PermissionError('MODEL_BOUND_ROOT_GO_REQUIRED')
    out=HERE/'late_model_bound_842_2018';out.mkdir(exist_ok=False)
    intent=dict(scope='MODEL_ONLY_ALL17_POTENTIAL_CURRENT_MEASUREMENTS_UPPER',
        Y_reads=0,raw_reads=0,quality=False,new_forecasts=0,actual_measurement_availability=False,
        independent_model_correctness_claim=False,fit_receipt_sha=fit_receipt_sha,forecast_receipt_sha=forecast_receipt_sha)
    (out/'RUN_INTENT.json').write_text(json.dumps(intent,sort_keys=True,indent=2)+'\n')
    checked(FIT/'FIT_RECEIPT.json',fit_receipt_sha);checked(FORECAST/'FORECAST_RECEIPT.json',forecast_receipt_sha)
    fit_receipt=json.loads((FIT/'FIT_RECEIPT.json').read_text())
    forecast=json.loads((FORECAST/'FORECAST_RECEIPT.json').read_text())
    if not (fit_receipt['completed'] is True and forecast['completed'] is True and forecast['fit_receipt_sha256']==fit_receipt_sha):
        raise ValueError('MODEL_BOUND_COMPLETE_RECEIPTS')
    scopes=[r for r in fit_receipt['scopes'] if r['tag']=='T2019' and r['block']=='2018']
    if len(scopes)!=1:raise ValueError('MODEL_BOUND_EXACT_OUTER2018')
    row=scopes[0];prefix=row['prefix_key']
    if not re.fullmatch('[0-9a-f]{64}',prefix) or row['fit']['path']!=f'fits/{prefix}.json':
        raise ValueError('MODEL_BOUND_FIT_PATH')
    fitpath=FIT/row['fit']['path'];checked(fitpath,row['fit']['sha256'])
    civilpath=FORECAST/'civil/T2019_2018.npz';checked(civilpath,forecast['civil_files']['T2019_2018.npz'])
    nativepaths={}
    for h in (1,5,22):
        record=forecast['files'][f'T2019_2018_{h}']
        if record['file']!=f'native/T2019_2018_{h}.npz' or record['fit_prefix_key']!=prefix:raise ValueError('MODEL_BOUND_NATIVE_PATH')
        nativepaths[h]=FORECAST/record['file'];checked(nativepaths[h],record['sha256'])
    # Other numeric JSON fields stay decimal strings; only whitelisted theta/location converted.
    fit=json.loads(fitpath.read_text(),parse_float=str,parse_int=str)
    if fit['prefix_key']!=prefix or fit['result']['status']!='COMPLETED':raise ValueError('MODEL_BOUND_FIT_SCOPE')
    import numpy as np
    from models_v2.gl3v.gibrid.dynamic_joint_a.parameters import decode
    from .LATE_MODEL_BOUND import envelope
    location=np.asarray(fit['prefix']['location'],float)
    diagonal=np.asarray(fit['result']['diagonal']['theta'],float)
    joint=np.asarray(fit['result']['selected_theta'],float)
    selected=fit['result']['selected']
    if selected not in ('FULL','DIAGONAL') or not np.array_equal(joint,np.asarray(fit['result']['full' if selected=='FULL' else 'diagonal']['theta'],float)):
        raise ValueError('MODEL_BOUND_AS_ISSUED_SELECTED_THETA')
    parameters=[decode(t,location) for t in (diagonal,joint)]
    fields=('s','names','tag','block','prefix_key','cut','end','fitted','rules','state_covariance','source_clock')
    with np.load(civilpath,allow_pickle=False) as archive:civil={k:archive[k].copy() for k in fields}
    if not (str(civil['tag'])=='T2019' and str(civil['block'])=='2018' and str(civil['prefix_key'])==prefix and bool(civil['fitted'])
            and tuple(civil['names'])==NAMES and tuple(civil['rules'])==('DYN842_D','DYN842_J')
            and str(civil['source_clock'])=='STATE9_RAW_DATE_LT_ORIGIN'):
        raise ValueError('MODEL_BOUND_CIVIL_METADATA')
    if not (civil['cut']==np.datetime64('2018-01-01') and civil['end']==np.datetime64('2018-12-31')
            and np.datetime64(int(fit['prefix']['cut']),'D')==civil['cut']):raise ValueError('MODEL_BOUND_CUT_BINDING')
    axis=civil['s'];P9=civil['state_covariance']
    if P9.shape!=(len(axis),2,18,18) or np.isnat(axis).any() or (axis[1:]<=axis[:-1]).any() or (axis<np.datetime64('2018-01-01')).any() or (axis>np.datetime64('2018-12-31')).any():
        raise ValueError('MODEL_BOUND_CIVIL_STATE_DOMAIN')
    axes={}
    for h,path in nativepaths.items():
        with np.load(path,allow_pickle=False) as archive:n={k:archive[k].copy() for k in ('s','names','h','tag','block','prefix_key')}
        if not (str(n['tag'])=='T2019' and str(n['block'])=='2018' and int(n['h'])==h and tuple(n['names'])==NAMES and str(n['prefix_key'])==prefix):raise ValueError('MODEL_BOUND_NATIVE_METADATA')
        at=axis.searchsorted(n['s'])
        if (at>=len(axis)).any() or not np.array_equal(axis[at],n['s']):raise ValueError('MODEL_BOUND_NATIVE_CIVIL_JOIN')
        axes[h]=set(at.tolist())
    rows=[]
    for t,day in enumerate(axis):
        if not any(t in value for value in axes.values()):continue
        for k,family in enumerate(('DYN842_D','DYN842_J')):
            upper,D=envelope(parameters[k],P9[t,k])
            for hi,h in enumerate((1,5,22)):
                if t not in axes[h]:continue
                for i,name in enumerate(NAMES):rows.append(dict(family=family,origin=str(day),ticker=name,h=h,
                    expected_gain_upper=float(upper[i,hi]),phi_common=float(parameters[k].phi[0]),
                    phi_private=float(parameters[k].phi[i+1]),loading=float(parameters[k].loading[i,0]),
                    Dgg=float(D[0,0]),Dii=float(D[i+1,i+1]),envelope='TRACE_NORM_RHO_2H'))
    summary=[]
    import math
    for family in ('DYN842_D','DYN842_J'):
        for h in (1,5,22):
            for name in NAMES:
                values=[r['expected_gain_upper'] for r in rows if (r['family'],r['h'],r['ticker'])==(family,h,name)]
                if not values:raise ValueError('MODEL_BOUND_EMPTY_TASK')
                summary.append(dict(family=family,h=h,ticker=name,n_origins=len(values),
                    mean_model_upper=math.fsum(values)/len(values),max_model_upper=max(values)))
    for filename,records in (('per_origin.csv',rows),('per51_summary.csv',summary)):
        with (out/filename).open('x') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    receipt=dict(intent,passed=True,fit_sha=row['fit']['sha256'],civil_sha=forecast['civil_files']['T2019_2018.npz'],
        rows=len(rows),task_summaries=len(summary),future_key_dates_read=False,trace_envelope_can_be_loose=True,
        native_sha256={h:forecast['files'][f'T2019_2018_{h}']['sha256'] for h in (1,5,22)},
        output_sha256={p.name:digest(p) for p in out.iterdir() if p.is_file()})
    (out/'RECEIPT.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print('PASS MODEL_ONLY ALL17 optimistic information upper; no actual cohort/Y/quality/new predictions')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fit-receipt-sha');parser.add_argument('--forecast-receipt-sha');parser.add_argument('--model-root-authorized',action='store_true');args=parser.parse_args()
    if not args.model_root_authorized or not args.fit_receipt_sha or not args.forecast_receipt_sha:raise SystemExit('CLOSED: root flag + exact immutable receipt SHAs required')
    run(args.fit_receipt_sha,args.forecast_receipt_sha,True)
