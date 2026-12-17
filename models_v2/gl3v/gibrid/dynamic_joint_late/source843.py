"""Draft bounded843 bridge: existing qualified source and immutable842 state/fit."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


def require_root(value):
    if value is not True:raise PermissionError('843_SEPARATE_ROOT_CURRENT_RV_GO_REQUIRED')


@dataclass
class Context:
    config: dict
    fit_receipt: dict
    fit_records: dict
    forecast_receipt: dict
    forecast_root: Path
    frames: dict


def load_context(root_read=False):
    require_root(root_read)  # Before config, saved theta, forecast or source IO.
    from ..dynamic_joint_a.run842_forecast_polish import preflight,REPO,digest,frozen
    config,fit_root,fit_receipt,fitsha,fit_records=preflight()
    root=REPO/'docs/plany/gibrid/early_842_forecasts_polish1'
    path=root/'FORECAST_RECEIPT.json';frozen(path);receipt=json.loads(path.read_text())
    from ..dynamic_joint_a.adapter842.keys import schedule
    keys=schedule();scopes={(d['tag'],d['block']) for d in keys.values()}
    if (not receipt['completed'] or set(receipt['files'])!=set(keys)
            or receipt['fit_receipt_sha256']!=fitsha
            or set(receipt['civil_files'])!={t+'_'+b+'.npz' for t,b in scopes}):
        raise ValueError('843_COMPLETE_IMMUTABLE842_DELIVERY_REQUIRED')
    if len(fit_records)!=13:raise ValueError('843_EXACT13_SAVED_FITS_REQUIRED')
    return Context(config,fit_receipt,fit_records,receipt,root,{})


def supplied_block(context,tag,block,root_read=False):
    """Returns one absolute J_LATE and untouched HELD_J; no labels or refit."""
    require_root(root_read)
    from ..dynamic_joint_a.adapter842.keys import schedule,NAMES,day
    from ..dynamic_joint_a.adapter842.readers import source
    from ..dynamic_joint_a.parameters import decode
    from ..dynamic_joint_a.run842_fit import digest
    from .adapter import issue
    definitions=schedule();key=f'{tag}_{block}_1'
    if key not in definitions:raise ValueError('843_DEV_SCOPE_ONLY')
    info=definitions[key];filename=tag+'_'+block+'.npz';path=context.forecast_root/'civil'/filename
    if digest(path)!=context.forecast_receipt['civil_files'][filename]:raise ValueError('843_CIVIL_BYTES_CHANGED')
    fields=('names','s','rules','forecasts','state_mean','state_covariance','fitted','prefix_key','cut','end')
    with np.load(path,allow_pickle=False) as data:
        fitted=bool(data['fitted']);packet={f:data[f].copy() for f in fields if fitted or f not in ('state_mean','state_covariance')}
    axis=np.arange(info['cut'],info['end']+np.timedelta64(1,'D'))
    if (tuple(packet['names'])!=NAMES or tuple(packet['rules'])!=('DYN842_D','DYN842_J')
            or not np.array_equal(packet['s'],axis) or packet['cut']!=info['cut'] or packet['end']!=info['end']):
        raise ValueError('843_ORIGINAL_CIVIL_METADATA')
    fitrow=next(r for r in context.fit_receipt['scopes'] if r['tag']==tag and r['block']==block)
    prefix=fitrow['prefix_key']
    if str(packet['prefix_key'])!=prefix:raise ValueError('843_STATE_FIT_PREFIX_MISMATCH')
    held=packet['forecasts'][1].copy();late=held.copy();bounds=np.full(held.shape,np.nan)
    relative=bounds.copy();days=np.zeros(len(axis),int)
    if fitted:
        fit=context.fit_records[prefix];p=decode(fit['result']['selected_theta'],fit['result']['location'])
        pi=np.asarray(fit['prefix']['pi'],float)
        if tag not in context.frames:
            context.frames[tag]=source(context.config['source_endpoints'][tag],root_read_allowed=True)
        frame=context.frames[tag]
        for at,stamp in enumerate(axis):
            origin=day(stamp);marks=frame.marks(origin,strict=True)
            result=issue(p,packet['state_mean'][at,1],packet['state_covariance'][at,1],origin-1,origin,
                tuple(m.payload() for m in marks),pi,context.config['tail'])
            late[at]=result['forecasts'];bounds[at]=result['log_error_bound']
            relative[at]=result['log_relative_error_bound'];days[at]=result['days_used']
    native={}
    for hi,h in enumerate((1,5,22)):
        delivery=f'{tag}_{block}_{h}';record=context.forecast_receipt['files'][delivery]
        path=context.forecast_root/record['file']
        if record['file']!='native/'+delivery+'.npz' or digest(path)!=record['sha256']:raise ValueError('843_NATIVE_BYTES_CHANGED')
        with np.load(path,allow_pickle=False) as data:
            s=data['s'].copy();old=data['forecasts'][1].copy()
            if str(data['prefix_key'])!=prefix or tuple(data['names'])!=NAMES or int(data['h'])!=h:raise ValueError('843_NATIVE_IDENTITY')
        at=axis.searchsorted(s)
        if (at>=len(axis)).any() or not np.array_equal(axis[at],s):raise ValueError('843_NATIVE_DATE_PROJECTION')
        np.testing.assert_array_equal(old,held[at,:,hi])
        native[delivery]=dict(s=s,h=h,late=late[at,:,hi],held=old,source_clock='CONDITIONAL_LATE_CURRENT_RV')
    return dict(s=axis,late=late,held=held,fitted=fitted,log_error_bound=bounds,
        log_relative_error_bound=relative,tail_days=days,native=native,
        fit_run=False,pi_refitted=False,new_information_policy=True)
