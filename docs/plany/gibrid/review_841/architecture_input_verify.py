"""Independent841 inputs/source/native/geometry audit. Actual flag required."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from .architecture_input_guard import authorize,OUT,HERE,ROOT,fields


def same(a,b):
    import numpy as np
    a,b=np.asarray(a),np.asarray(b);assert a.shape==b.shape
    if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-10,equal_nan=True)
    elif a.dtype.kind=='M':
        np.testing.assert_array_equal(np.isnat(a),np.isnat(b));ok=~np.isnat(a);np.testing.assert_array_equal(a[ok],b[ok])
    else:np.testing.assert_array_equal(a,b)


def run(args):
    permit,manifest,lineage=authorize(args)
    import numpy as np
    import pandas as pd
    from docs.plany.gibrid.source_cboe_dated_close_api.api import load
    from .architecture_source import Cache
    from . import architecture_input_native as native,reserve_input_reference as math
    from ..review_840_A1.head_verify_io import anchors
    from models_v2.gl3v.gibrid.own_lj_io import packet
    cache=Cache(load(Path(permit['source_api_grant_path'])));names=tuple(permit['fixed17'])
    parentmeta=json.loads((ROOT/'civil_provider_dev/data/manifest.json').read_text())
    summaries=[];artifacts=[]
    for tag,year in (('full',2016),('T2019',2018)):
        frame=pd.read_parquet(permit['source_path'],columns=['ticker','date','rv','jump'],
            filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(f'{year}-12-31'))]).sort_values(['ticker','date'])
        rows=sorted((str(r.date.date()),str(r.ticker)) for r in frame.itertuples(index=False))
        assert len(rows)==len(set(rows))==permit['keys_prefixes'][tag]['rows']
        assert sha256(''.join(d+','+n+'\n' for d,n in rows).encode()).hexdigest()==permit['keys_prefixes'][tag]['keys_sha256']
        axis,parents,ledger_sha=anchors(parentmeta,tag)
        blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        for block in blocks:
            period=pd.Period(block,freq='Q' if 'Q' in block else 'Y');cut=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
            civil=np.arange(cut,end+np.timedelta64(1,'D'),dtype='datetime64[D]')
            old=[native.load(lineage,f'{tag}_{block}_{h}',cut,names) for h in (1,5,22)]
            kge,at=native.geometry(frame,names,old,civil)
            train=cache.table(old[0]['train_s']);source=cache.table(civil)
            ai=np.searchsorted(axis,civil);same(axis[ai],civil)
            for hi,h in enumerate((1,5,22)):
                key=f'{tag}_{block}_{h}';record=manifest['arrays'][key]
                with np.load(OUT/record['file'],allow_pickle=False) as archive:
                    assert len(archive.files)==len(set(archive.files)) and set(archive.files)<=fields()
                    data={k:archive[k].copy() for k in archive.files}
                legacy=old[hi];parent=parents[hi,ai]
                for name,val in dict(tag=tag,block=block,h=h,names=names,cut=cut,end=end,s=legacy['query_s'],civil_s=civil,query_civil_index=at).items():same(data[name],val)
                for name in ('train_s','train_v','train_i','train_z','train_LJ','train_pathvalid'):same(data[name],legacy[name])
                spec=math.prepare(legacy['train_s'],legacy['train_v'],legacy['train_i'],legacy['train_z'],legacy['train_pathvalid'],
                    train['known'],train['date'],train['ratio'],train['coordinates'],train['c'],cut)
                if 'geometry' in spec:
                    cc=np.full((len(civil),4),np.nan);level=np.full((len(civil),15),np.nan);u=np.full(len(civil),np.nan)
                    known=np.flatnonzero(source['known']);c,q,r=math.transform(spec['geometry'],source['coordinates'][known],source['c'][known])
                    cc[known],u[known]=c,r
                    if q.shape[1]==15:level[known]=q
                else:cc=np.full((len(civil),4),np.nan);level=np.full((len(civil),15),np.nan);u=np.full(len(civil),np.nan)
                leg=kge['path']&kge['raw_ok']&legacy['old_active']
                sup=math.query_support(spec,u[at],source['known'][at],kge['path'][at],leg[at],kge['z'][at],parent[at])
                csup=math.query_support(spec,u,source['known'],kge['path'],leg,kge['z'],parent)
                spec['potential']=sup['potential'];past={}
                for name,value in spec.items():
                    spec_fields={'geometry_'+k:v for k,v in value.items()} if name=='geometry' else {name:value}
                    for field,val in spec_fields.items():
                        same(data[field],val)
                        if field!='potential':past[field]=data[field]
                assert sha256(packet(past)).hexdigest()==str(data['parameter_sha'])==record['parameter_sha']
                for label,table in (('train',train),('civil',source),('query',{k:v[at] for k,v in source.items()})):
                    for name,val in table.items():same(data[label+'_source_'+name],val)
                for field,val in sup.items():same(data[field],val)
                for field,val in csup.items():
                    if field!='potential':same(data['civil_'+field.removeprefix('query_')],val)
                for prefix,sample in (('query',at),('civil',slice(None))):
                    for name,val in dict(z=kge['z'][sample],LJ=parent[sample],legacy_valid=leg[sample],pathvalid=kge['path'][sample],C=cc[sample],level=level[sample],u=u[sample]).items():same(data[prefix+'_'+name],val)
                keys,rr=native.references(frame,legacy,h,tag,lineage,names);same(data['train_key'],keys);same(data['train_row'],rr)
                expected=dict(source_native_sha=lineage['records'][key]['native835']['sha256'],source_parent_sha=lineage['records'][key]['civil_native']['sha256'],
                    source_private_active_sha=lineage['records'][key]['legacy_private_active']['sha256'],source_api_grant_sha=permit['source_api_grant_sha256'],source_lineage_sha=permit['lineage_manifest_sha256'],source_ledger_sha=ledger_sha)
                for field,val in expected.items():same(data[field],val)
                summaries.append(dict(branch=tag,block=block,h=h,active=len(spec['active']),rank=list(map(int,spec['rank'])),policy=str(spec['policy']),teachers=len(spec['take']),potential=bool(sup['potential'])))
                artifacts.append(dict(file=record['file'],sha256=record['sha256']));print('PASS independent841 '+key,flush=True)
    assert summaries==manifest['blocks'];gates=[]
    for tag in ('full','T2019'):
        for h in (1,5,22):
            part=[r for r in summaries if r['branch']==tag and r['h']==h];q=[r for r in part if 'Q' in r['block']];outer=[r for r in part if 'Q' not in r['block']][0]
            wins=sum(r['potential'] for r in q);gates.append(dict(branch=tag,h=h,quarters=wins,total=len(q),outer=outer['potential'],passed=4*wins>=3*len(q) and outer['potential']))
    assert gates==manifest['gates'] and bool(manifest['passed'])==all(r['passed'] for r in gates)
    result=dict(scope='OPTIONS841_DEV_INPUT_ONLY',passed=True,files=54,primary_manifest_sha256=args.manifest_sha256,
        input_auth_sha256=permit['input_auth_sha256'],source_code_lock_sha256=permit['source_code_lock_sha256'],lineage_identity_sha256=permit['lineage_manifest_sha256'],
        numerical_freeze_sha256=permit['numerical_freeze_sha256'],source_api_grant_sha256=permit['source_api_grant_sha256'],global_potential_passed=all(r['passed'] for r in gates),gates=gates,
        source_clock_verified=True,source_values_verified=True,native_private_lineage_verified=True,same_origin_h_verified=True,weights_geometry_rank_verified=True,all_civil_native_projection=True,
        current_Y_reads=0,head_fit=0,quality=0,final=0,artifacts=artifacts)
    path=HERE/'INPUT_ACTUAL_VALIDATION.json'
    if args.check:assert json.loads(path.read_text())==result
    else:
        with path.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent841 exact54/source/native/geometry/rank; HEAD/Y/quality0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-root-authorized',action='store_true')
    for k in ('manifest','auth','lock','lineage'):parser.add_argument('--'+k+'-sha256',default='')
    parser.add_argument('--check',action='store_true');run(parser.parse_args())
