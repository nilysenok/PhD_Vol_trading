"""Genuine-only closed factual rates; explicit DATA-only macro preparation."""
import argparse,hashlib,inspect,json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
MACRO_REL=Path('moex_discovery/data/external/macro/raw/key_rate_cbr.parquet')
UPPER=pd.Timestamp('2026-02-04')
LAST=pd.Timestamp('2026-02-03')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat(path):
    s=Path(path).stat()
    return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)


def regular(root,rel):
    root=Path(root).resolve();rel=Path(rel)
    if rel.is_absolute() or '..' in rel.parts:raise ValueError('closed rate relative named role')
    p=root
    for part in rel.parts:
        p=p/part
        if p.is_symlink():raise ValueError('closed rate symlink component')
    if not p.is_file() or not p.resolve().is_relative_to(root):raise ValueError('closed rate regular contained role')
    return p


def macro_series(q):
    """Unchanged old reduction on already bounded full q; no resample/fill."""
    clock=pd.DatetimeIndex(pd.to_datetime(q['date']))
    if clock.hasnans or clock.tz is not None or (clock>=UPPER).any():raise ValueError('macro exposed clock outside accepted prefix')
    return q.set_index(pd.to_datetime(q['date']))['value'].sort_index()/100.0


def encode(series):
    return dict(version='GENUINE49_CLOSED_FACTUAL_MACRO_V1',role='GENUINE_ONLY_FACTUAL_MACRO',
        observed_strict_upper='2026-02-04',normalization_count=1,normalization='old sparse sort_index /100; no calendarfill',
        dates=[str(x) for x in series.index],values=[float(x) for x in series.values],
        index_dtype=series.index.values.dtype.str,index_name=series.index.name,
        series_dtype=str(series.dtype),series_name=series.name)


def decode(path):
    d=json.loads(Path(path).read_text())
    if d.get('version')!='GENUINE49_CLOSED_FACTUAL_MACRO_V1' or d.get('role')!='GENUINE_ONLY_FACTUAL_MACRO' or d.get('observed_strict_upper')!='2026-02-04' or type(d.get('normalization_count')) is not int or d['normalization_count']!=1:raise ValueError('macro snapshot role/normalization')
    if d.get('series_dtype')!='float64' or any(pd.Timestamp(x).tzinfo is not None for x in d['dates']):raise ValueError('macro codec dtype/timezone')
    a=np.asarray(d['dates'],dtype=d['index_dtype']);v=np.asarray(d['values'],np.float64)
    if a.ndim!=1 or v.shape!=a.shape or not len(a) or np.isnat(a).any() or (a>=np.datetime64(UPPER)).any() or not np.isfinite(v).all() or (np.diff(a)<np.timedelta64(0,'ns')).any():raise ValueError('macro sparse index/values')
    return pd.Series(v,index=pd.DatetimeIndex(a,name=d['index_name']),dtype=d['series_dtype'],name=d['series_name'])


def closed_rate(kind,macro,vladelec,*,last):
    if kind not in ('macro','vladelec'):raise ValueError('unknown closed factual rate kind')
    if pd.Timestamp(last)>LAST:raise ValueError('selected factual-rate consumer exceeds accepted03Feb window')
    return (macro if kind=='macro' else vladelec).copy()


def validate(root,candidate,binding):
    refs={}
    for key in ('macro_rf','macro_provenance'):
        ref=binding.get(key,{})
        if set(ref)!={'path','sha256'} or binding['files'].get(ref['path'])!=ref['sha256']:raise ValueError('explicit closed macro refs required')
        path=regular(candidate,ref['path'])
        if sha(path)!=ref['sha256']:raise ValueError('closed macro ref drift')
        refs[key]=path
    p=json.loads(refs['macro_provenance'].read_text())
    if p.get('kind')!='GENUINE49_BOUNDED_FACTUAL_MACRO_V1' or p.get('strict_upper')!='2026-02-04' or p.get('materialized_ge_upper')!=0 or p.get('original_payload_sha256','forbidden') is not None or p.get('original_STAT_before')!=p.get('original_STAT_after'):raise ValueError('closed macro provenance/bound')
    if p['original_STAT_after']!=stat(Path(root)/MACRO_REL) or Path(p['original_source']).resolve()!=(Path(root)/MACRO_REL).resolve():raise ValueError('macro original STAT/path drift')
    if p.get('normalization_count')!=1 or p.get('model_origin')!='full_available_prefix_no_lower_crop' or p['snapshot']['sha256']!=binding['macro_rf']['sha256'] or len(p.get('full_q_bounded_sha256',''))!=64:raise ValueError('macro provenance role/normalization/fullq')
    if p.get('preparer_source_sha256')!=binding['files'].get('tests/trend49/global_rates49.py'):raise ValueError('macro approved preparer/source role drift')
    if p.get('actual_train_terminal',{}).get('sha256')!=binding['refs']['TERMINAL']['sha256']:raise ValueError('macro DATA prep TRAIN lineage')
    return decode(refs['macro_rf'])


def install(root,candidate,binding,modules,reads):
    """Install on the actual shared library alias, leaving fact_rate math intact."""
    macro=validate(root,candidate,binding)
    # Existing authenticated once-normalized VLA decoder remains unchanged.
    from_module=modules['chest_lib'];library=modules['cel_dannye'].L
    if from_module.L is not library:raise ValueError('factual shared module identity differs')
    import importlib
    itog=importlib.import_module('cel_itog_lib')
    vla_ref=binding['factual_rf'];vla_path=regular(candidate,vla_ref['path'])
    if sha(vla_path)!=vla_ref['sha256']:raise ValueError('closed VLA snapshot drift')
    d=json.loads(vla_path.read_text())
    if d.get('version')!='GENUINE49_CLOSED_FACTUAL_RF_V1' or d.get('observed_strict_upper')!='2026-01-01' or d.get('generated_calendar_end')!='2026-02-27':raise ValueError('VLA cannot be replaced by macro/report/TRAIN')
    a=np.asarray(d['dates'],dtype=d['index_dtype']);v=np.asarray(d['values'],np.float64)
    if a.ndim!=1 or a.shape!=v.shape or not len(a) or np.isnat(a).any() or not np.isfinite(v).all() or not np.all(np.diff(a)==np.timedelta64(1,'D')) or a[-1]!=np.datetime64('2026-02-27'):raise ValueError('VLA codec')
    vla=pd.Series(v,index=pd.DatetimeIndex(a,name=d['index_name']),name=d['series_name'],dtype=d['series_dtype'])
    def provider(kind):
        caller=inspect.currentframe().f_back
        if kind not in ('macro','vladelec'):raise ValueError('unknown closed factual rate kind')
        if caller.f_code is not itog.fact_rate.__code__:raise PermissionError('global factual rate only selected unchanged fact_rate consumer')
        last=caller.f_locals['last'];result=closed_rate(kind,macro,vla,last=last)
        reads.append(dict(path=str(candidate/binding['macro_rf' if kind=='macro' else 'factual_rf']['path']),operation='closed_factual_rate_provider',kind=kind,last=str(last),role='genuine-only derived reference validation'))
        return result
    library.kr_series=provider


def approval(path,digest,source):
    if sha(path)!=digest:raise ValueError('macro DATA parent proof SHA')
    p=json.loads(Path(path).read_text())
    if p.get('status')!='PASS' or p.get('authorized_operation')!='genuine49_macro_data_prep_only' or p.get('authorized_by')!='/root' or p.get('strict_upper')!='2026-02-04':raise ValueError('separate genuine-only MACRO DATA GO required')
    if Path(p['macro_source']).resolve()!=Path(source).resolve() or p['macro_STAT']!=stat(source):raise ValueError('macro fixed source STAT drift')
    if p['preparer_source_sha256']!=sha(__file__):raise ValueError('approved macro preparer source drift')
    ref=p['actual_train_terminal']
    if sha(ref['path'])!=ref['sha256']:raise ValueError('actual TRAIN terminal changed')
    t=json.loads(Path(ref['path']).read_text())
    if t.get('stage')!='run8' or t.get('completed') is not True or t.get('frozen_before_after_exact') is not True:raise ValueError('actual TRAIN precedes genuine-only prep')
    return p


def extract(source,out,provenance,*,parent_proof,parent_proof_sha):
    source=Path(source).resolve();out=Path(out).absolute();provenance=Path(provenance).absolute()
    # /tmp is a system alias on macOS, not a user-provided destination redirect.
    def canonical_tmp(path):
        return Path('/tmp').resolve()/path.relative_to('/tmp') if path.is_relative_to('/tmp') else path
    out=canonical_tmp(out);provenance=canonical_tmp(provenance)
    if source!=(ROOT/MACRO_REL).resolve():raise ValueError('macro exact fixed original only')
    p=approval(parent_proof,parent_proof_sha,source);before=stat(source)
    for path in (out,provenance):
        if path.exists() or path.is_symlink() or path.resolve().is_relative_to(ROOT.resolve()) or any(x.is_symlink() for x in path.parents):raise ValueError('macro exclusive nonROOT outputs/no symlink')
    if out.resolve()==provenance.resolve():raise ValueError('macro outputs must differ')
    dataset=ds.dataset(source,format='parquet');field=dataset.schema.field('date')
    if not (pa.types.is_date(field.type) or pa.types.is_timestamp(field.type)):raise ValueError('macro Arrow date/timestamp source clock')
    cutoff=pa.scalar(UPPER.to_pydatetime(),type=field.type) if pa.types.is_timestamp(field.type) else pa.scalar(UPPER.date(),type=field.type)
    q=dataset.to_table(filter=ds.field('date')<cutoff).to_pandas()
    clock=pd.DatetimeIndex(pd.to_datetime(q['date']))
    if clock.hasnans or clock.tz is not None or (clock>=UPPER).any():raise ValueError('macro returned upper-bound violation')
    full=hashlib.sha256(pd.util.hash_pandas_object(q,index=True).values.tobytes()).hexdigest()
    series=macro_series(q);payload=encode(series)
    if stat(source)!=before:raise ValueError('macro STAT changed after bounded read')
    out.parent.mkdir(parents=True,exist_ok=True);provenance.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as h:json.dump(payload,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
    pd.testing.assert_series_equal(decode(out),series,check_exact=True)
    proof=dict(kind='GENUINE49_BOUNDED_FACTUAL_MACRO_V1',original_source=str(source),original_STAT_before=before,original_STAT_after=stat(source),
        original_payload_sha256=None,strict_upper='2026-02-04',materialized_ge_upper=0,model_origin='full_available_prefix_no_lower_crop',
        full_q_bounded_sha256=full,normalization_count=1,rows=len(q),first=str(clock.min()),last=str(clock.max()),
        physical_encoded_future_pages='UNKNOWN; Arrow returned/materialized bound only',snapshot=dict(path=str(out),sha256=sha(out)),
        parent_proof=dict(path=str(parent_proof),sha256=parent_proof_sha),actual_train_terminal=p['actual_train_terminal'],
        preparer_source_sha256=sha(__file__),new_MAIN_model_or_trial=False,role='genuine-only factual macro; not TRAIN/candidate/reportRF')
    if stat(source)!=before:raise ValueError('macro STAT changed before final proof')
    with provenance.open('x') as h:json.dump(proof,h,sort_keys=True,indent=2);h.write('\n')
    return proof


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--go',action='store_true')
    for name in ('out','provenance','parent-proof','parent-proof-sha'):p.add_argument('--'+name)
    a=p.parse_args()
    if not a.go:print('PLAN ONLY: genuine-only factual MACRO; separate signed DATA GO required');return
    if not all((a.out,a.provenance,a.parent_proof,a.parent_proof_sha)):p.error('GO requires all exclusive output/proof arguments')
    print(json.dumps(extract(ROOT/MACRO_REL,a.out,a.provenance,parent_proof=a.parent_proof,parent_proof_sha=a.parent_proof_sha),sort_keys=True))
if __name__=='__main__':main()
