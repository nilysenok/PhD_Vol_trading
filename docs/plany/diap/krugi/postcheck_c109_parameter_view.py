"""One certified logical integer column; original tables/bytes never changed."""
import hashlib
import math
import numbers
import struct
import pandas as pd
import pyarrow as pa


def integer(value):
    if isinstance(value,bool) or not isinstance(value,numbers.Integral):
        raise ValueError('Authority must be a raw integer, not a coerced/default value')
    value=int(value)
    if not -2**63<=value<2**63:
        raise ValueError('Authority outside int64')
    return value


def frame_hash(frame):
    sink=pa.BufferOutputStream();table=pa.Table.from_pandas(frame,preserve_index=True)
    with pa.ipc.new_stream(sink,table.schema) as writer:writer.write_table(table)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def _unique(frame,keys):
    if not set(keys).issubset(frame) or frame.duplicated(keys).any():
        raise ValueError('Authority IDs missing/duplicated')
    return {tuple(row[k] for k in keys):row for row in frame.to_dict('records')}


def unchanged(raw,logical):
    if list(raw)!=list(logical) or not raw.index.equals(logical.index):
        raise ValueError('Canonical view changed column/index inventory')
    pd.testing.assert_frame_equal(raw.drop(columns='parameter'),logical.drop(columns='parameter'),
        check_exact=True,check_dtype=True,check_names=True)


def _witness(row,opps,fits,expected):
    key=(row['sample_id'],row['ticker'])
    fit_key=(row['model_id'],)
    if key not in opps or fit_key not in fits:
        raise ValueError('Orphan campaign authority')
    opp,fit=opps[key],fits[fit_key]
    for field in ('signal_bar','signal_time'):
        if row[field]!=opp[field]:raise ValueError('Campaign/opportunity identity differs')
    for field in ('fit_cutoff','group'):
        if pd.isna(row[field]) or row[field]!=fit[field]:
            raise ValueError('Campaign exact group/July snapshot differs')
    if integer(fit['year'])!=pd.Timestamp(row['fit_cutoff']).year:
        raise ValueError('Fit year differs from exact cutoff')
    if integer(opp['parameter'])!=expected or integer(fit['parameter'])!=expected:
        raise ValueError('Integer authorities disagree')
    return dict(sample_id=row['sample_id'],ticker=row['ticker'],campaign=integer(row['campaign']),
        model_id=row['model_id'],fit_cutoff=str(row['fit_cutoff']),group=integer(row['group']),
        opportunity_parameter=integer(opp['parameter']),fit_parameter=integer(fit['parameter']))


def canonical_view(tables,metadata,name,role,view_key,bindings,rule):
    if not bindings.get('original_integrity_verified'):
        raise ValueError('Original bytes/schema must be verified before logical view')
    if not bindings.get('context_sha256') or not bindings.get('artifact_records') or not bindings.get('manifest_binding'):
        raise ValueError('Original context/artifact certificate missing')
    if 'parameter' not in metadata:
        raise ValueError('Missing manifest parameter; native default is forbidden')
    expected=integer(metadata['parameter'])
    if integer(rule(name,expected))!=expected:
        raise ValueError('Archived registered rule differs')
    raw=tables['campaigns'];logical=dict(tables)
    if role!='author' or name not in ('S5-3','S6-3') or view_key!='primary':
        return logical,dict(changes=[],context_sha256=bindings['context_sha256'])
    if 'parameter' not in raw and len(raw):
        raise ValueError('Affected AUTHOR campaigns parameter missing')
    if raw.empty:return logical,dict(changes=[],context_sha256=bindings['context_sha256'])
    if str(raw['parameter'].dtype)!='float64' and not pd.api.types.is_integer_dtype(raw['parameter'].dtype):
        raise ValueError('Only known binary64 or already-integer campaign schema is allowed')
    _unique(raw,['ticker','campaign'])
    opps=_unique(tables['opportunities'],['sample_id','ticker'])
    fits=_unique(tables['model_fits'],['model_id']);values=[];changes=[]
    for order,row in enumerate(raw.to_dict('records')):
        witness=_witness(row,opps,fits,expected);value=row['parameter']
        if isinstance(value,bool) or not isinstance(value,numbers.Real) or pd.isna(value):
            raise ValueError('Campaign parameter is null/bool/non-numeric')
        if isinstance(value,numbers.Integral):number=integer(value)
        else:
            if not isinstance(value,float) or not math.isfinite(value) or abs(value)>2**53-1 or int(value)!=value:
                raise ValueError('Campaign float is nonfinite/fractional/unsafe')
            number=int(value)
            if float(number)!=value:raise ValueError('Campaign float is not exact')
        if number!=expected:raise ValueError('Campaign parameter disagrees with all authorities')
        values.append(number)
        changes.append(dict(row=order,**witness,old_type=type(value).__name__,old_repr=repr(value),
            type_changed=not isinstance(value,numbers.Integral),
            old_binary64=struct.pack('>d',value).hex() if isinstance(value,float) else None,
            new_integer=number,manifest_parameter=expected,rule_parameter=expected))
    result=raw.copy(deep=True);result['parameter']=pd.array(values,dtype='int64')
    unchanged(raw,result);logical['campaigns']=result
    certificate=dict(context_sha256=bindings['context_sha256'],artifacts=bindings['artifact_records'],
        manifest=bindings['manifest_binding'],
        original_logical_sha256=frame_hash(raw),canonical_logical_sha256=frame_hash(result),
        original_schema={k:str(v) for k,v in raw.dtypes.items()},rows=len(raw),
        role=role,name=name,view=view_key,column='campaigns.parameter',changes=changes)
    return logical,certificate
