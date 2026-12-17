"""Read-only summaries of existing fixed diagnostics, never a new predictor."""
from hashlib import sha256
import json
import numpy as np


def totals(row):
    return {f:sum(v[f] for v in row) for f in ('ordinary','profile','scale','linear_gain','convex_cost')}


def h_record(key,data):
    p,m=data['rich_projection'],data['rich_heldout']
    geometry={k:p[k] for k in ('knots','basis_mean','ell_mean','c_mean','coefficient','tau') if k in p}
    digest=sha256()
    for name,value in geometry.items():
        a=np.asarray(value,dtype='<f8');digest.update(name.encode());digest.update(str(a.shape).encode());digest.update(a.tobytes())
    moment=m['moment']
    return dict(key=key,cut=data['context']['cut'],policy=m['policy'],status=p['status'],
        reason=p.get('reason',''),issued_L_is_fitted=m['issued_L_is_fitted'],geometry_id=digest.hexdigest(),
        tau=p.get('tau'),retained_rank=p.get('retained_nuisance_rank'),residual_rank=p.get('residual_rank'),
        coverage_weight=m['coverage_weight'],unavailable_weight=m['unavailable_weight'],
        moment_inf=float(abs(moment).max()) if moment is not None else None,
        moment_l2=float(np.sqrt((moment*moment).sum())) if moment is not None else None)


def component_rows(key,data):
    if not data['components']['fitted_LS']:return []
    w,ok=data['original_weights'],data['original_mask'];rows=[]
    for label in ('SL','LA','SK'):
        source=data['components'][label]
        if label=='SK':
            fields=dict(shape_raw=source['shape'],cap_residual=source['actual']-source['shape'],issued_total=source['actual'])
        else:fields={k:source[k] for k in ('private','common','calendar','level','shape','cap_residual')}
        slope=w*(data['contrasts'][label]['cells']['rho']-1)
        for field,value in fields.items():
            rows.append(dict(key=key,contrast=label,component=field,
                linear_gain=float((slope[ok]*value[ok]).sum()),
                action_mean=float((w[ok]*value[ok]).sum()),
                action_rms=float(np.sqrt((w[ok]*value[ok]**2).sum()))))
    return rows


def target_carrier(maps):
    def keyed(rows):return {(r['branch'],r['name'],r['target_date']):r for r in rows}
    groups={name:keyed(rows) for name,rows in maps.items()};first=groups['ALJ'];out=[]
    for rows in groups.values():
        if set(rows)!=set(first):raise ValueError('FIXED_EVENT_DOMAIN_DIFFERS')
    for identity,event in sorted(first.items()):
        members={h:sorted(r['origin'] for r in rows) for h,rows in event['by_h'].items()}
        for rows in groups.values():
            other={h:sorted(r['origin'] for r in entries) for h,entries in rows[identity]['by_h'].items()}
            if other!=members:raise ValueError('FIXED_EVENT_MEMBERS_DIFFER')
        out.append(dict(branch=identity[0],name=identity[1],target_date=identity[2],
            horizons='|'.join(map(str,event['horizons'])),h1_members=len(members.get('1',[])),
            h5_members=len(members.get('5',[])),h22_members=len(members.get('22',[]))))
    return out


def source_carrier(events):
    rows=[]
    for e in events:
        dates=[d for group in e['by_h'].values() for d in group]
        row=dict(branch=e['branch'],source_id=e['source_id'],first_origin=min(dates),last_origin=max(dates))
        for h in (1,5,22):
            members=e['by_h'].get(str(h),{})
            row[f'h{h}_origins']=len(members);row[f'h{h}_scored_origins']=sum(n>0 for n in members.values())
        rows.append(row)
    return rows
