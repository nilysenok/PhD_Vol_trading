"""Independent acceptance of published R10B labels/certificate; no author code."""
import argparse
import gzip
import json
from fractions import Fraction
import numpy as np
import pandas as pd
from inputs import HERE,RES
from certificate_io import decode,check_witness,NAMES,FIELDS
from aggregate import Bounds,partition_risk,bit_bounds,information_gain,target_status


def align(a,b):
    p=max(a.power,b.power)
    return a.lo<<(p-a.power),a.hi<<(p-a.power),b.lo<<(p-b.power),b.hi<<(p-b.power)


def containment(outer,inner):
    ol,ou,il,iu=align(outer,inner)
    contained=(ol<=il)&(iu<=ou);bad=(ou<il)|(iu<ol);open_=~contained&~bad
    return contained,bad,open_


def validate_labels(path):
    columns=['date','d','reason','Z','M','ticker','quarter']
    frames=[]
    for p in [HERE/'LABELS.csv',path]:
        x=pd.read_csv(p,dtype=str,keep_default_na=False)
        assert set(x)==set(columns) and len(x)==4284
        x=x[columns]
        for c in ['date','d']:x[c]=pd.to_datetime(x[c].replace('',pd.NaT)).astype('datetime64[ns]')
        for c in ['Z','M','quarter']:
            assert x[c].str.fullmatch('[0-9]+').all();x[c]=x[c].astype(np.int64)
        assert x.date.dt.year.eq(2019).all() and x.quarter.eq(x.date.dt.quarter).all()
        assert x.M.isin([0,1]).all() and x.Z.isin([0,1]).all() and x.loc[x.M.eq(1),'Z'].eq(0).all()
        assert x.loc[x.d.notna(),'d'].lt(x.loc[x.d.notna(),'date']).all()
        assert x.loc[x.d.isna(),'reason'].eq('unknown').all()
        assert x.loc[x.M.eq(0),'reason'].eq('ok').all()
        assert not x.duplicated(['ticker','date']).any()
        assert set(x.ticker)==set(NAMES) and x.groupby('ticker').size().eq(252).all()
        frames.append(x.sort_values(['ticker','date']).reset_index(drop=True))
    pd.testing.assert_frame_equal(*frames,check_exact=True)
    return frames[0]


def dense(cells,part,power,actions):
    size={'H':68,'M':136,'Z':272}[part]
    lo=np.zeros((size,actions),object);hi=lo.copy();n=np.zeros(size,np.int64)
    for (p,key),c in cells.items():
        if p!=part:continue
        i=NAMES.index(key[0]);idx=4*i+key[1]-1
        for bit in key[2:]:idx=2*idx+bit
        lo[idx]=c.lo<<(power-c.power);hi[idx]=c.hi<<(power-c.power);n[idx]=c.n
    return lo,hi,n


def require_encloses(claim,derived,name):
    if not (claim.lower<=derived.lower and derived.upper<=claim.upper):
        raise ValueError(f'Claim {name} not certified by declared cell endpoints; retain original and investigate')


def compare(authorized):
    assert authorized,'Separate R10B signal required'
    assert json.loads((HERE/'COMPUTE.json').read_text())['status']=='INDEPENDENT_COMPUTED_PENDING_PRIMARY_COMPARISON'
    labels=validate_labels(RES/'r10b/out/labels.csv')
    own_payload=gzip.open(HERE/'INDEPENDENT.json.gz','rt').read()
    _,own_bounds,own_cells=decode(own_payload,1053)
    primary_payload=(RES/'r10b/out/certificate.json').read_text()
    _,primary_bounds,primary_cells=decode(primary_payload,1053)
    assert set(own_cells).issubset(primary_cells), 'Every nonempty independent cell must be present'
    counters=dict(cells=0,action_intervals=0,contained=0,disjoint=0,unresolved=0)
    for key,c in primary_cells.items():
        check_witness(c)
        if key not in own_cells:
            assert c.n==0 and np.all(c.lo==0) and np.all(c.hi==0);continue
        independent=own_cells[key];assert c.n==independent.n
        ok,bad,unresolved=containment(c,independent)
        counters['cells']+=1;counters['action_intervals']+=len(ok);counters['contained']+=int(ok.sum());counters['disjoint']+=int(bad.sum());counters['unresolved']+=int(unresolved.sum())
    (HERE/'CELL_COMPARISON.json').write_text(json.dumps(counters,indent=2)+'\n')
    assert counters['disjoint']==0,'Contradictory cell bounds: stop'
    assert counters['unresolved']==0,'Containment unresolved: refine own precision, never accept overlap as proof'
    power=max(c.power for c in primary_cells.values());actions=1053
    zl,zh,zn=dense(primary_cells,'Z',power,actions);ml,mh,mn=dense(primary_cells,'M',power,actions);hl,hh,hn=dense(primary_cells,'H',power,actions)
    # Child sums must equal parent endpoints exactly, before taking any minimum.
    np.testing.assert_array_equal(ml,zl.reshape(136,2,actions).sum(axis=1));np.testing.assert_array_equal(mh,zh.reshape(136,2,actions).sum(axis=1))
    np.testing.assert_array_equal(hl,ml.reshape(68,2,actions).sum(axis=1));np.testing.assert_array_equal(hh,mh.reshape(68,2,actions).sum(axis=1))
    np.testing.assert_array_equal(mn,zn.reshape(136,2).sum(axis=1));np.testing.assert_array_equal(hn,mn.reshape(68,2).sum(axis=1))
    counts=labels.groupby('ticker').size().reindex(NAMES).to_numpy(np.int64)
    CH,_=partition_risk(hl,hh,np.repeat(np.arange(17),4),counts,q=power,names=17,cell_counts=hn)
    CM,_=partition_risk(ml,mh,np.repeat(np.arange(17),8),counts,q=power,names=17,cell_counts=mn)
    CZ,_=partition_risk(zl,zh,np.repeat(np.arange(17),16),counts,q=power,names=17,cell_counts=zn)
    VM,rawM=information_gain(ml,mh,mn[::2],mn[1::2],np.repeat(np.arange(17),4),counts,q=power,names=17)
    VB,UB,_,rawB=bit_bounds(zl,zh,zn[::2],zn[1::2],np.repeat(np.arange(17),8),counts,q=power,names=17)
    VM=VM.intersect(CH.subtract(CM));VB=VB.intersect(CM.subtract(CZ))
    VB=VB.intersect(Bounds(Fraction(0),UB.upper))
    derived=dict(C_H=CH,C_M=CM,C_Z=CZ,V_missing=VM,V_bit=VB,U_bit=UB)
    for key in FIELDS:
        require_encloses(primary_bounds[key],derived[key],key)
        own_bounds[key].intersect(primary_bounds[key])
    if primary_bounds['V_bit'].lower>primary_bounds['U_bit'].upper:raise ValueError('V_bit/U_bit contradiction')
    if primary_bounds['C_H'].upper<primary_bounds['C_M'].lower or primary_bounds['C_M'].upper<primary_bounds['C_Z'].lower:raise ValueError('Nested-risk contradiction')
    records=[]
    for key in FIELDS:
        a,b=own_bounds[key],primary_bounds[key]
        row=dict(name=key,independent_lower=str(a.lower),independent_upper=str(a.upper),primary_lower=str(b.lower),primary_upper=str(b.upper),derived_exact=(b==derived[key]))
        if key.startswith('C_'):
            row['target_independent']=target_status(a);row['target_primary']=target_status(b)
            assert row['target_independent']==row['target_primary']
        records.append(row)
    pd.DataFrame(records).to_csv(HERE/'BOUND_COMPARISON.csv',index=False)
    extras=output_checks(primary_bounds)
    result=dict(status='PASS',labels=4284,physical_prefixes=68,cell_counts=counters,all_parent_sums_exact=True,all_witnesses_valid=True,bounds=6,source_endpoints_independently_certified=True,target_status={k:target_status(v) for k,v in own_bounds.items() if k.startswith('C_')},no_primary_code_read=True,outputs=extras)
    (HERE/'CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
def _entry():
    p=argparse.ArgumentParser();p.add_argument('--authorized',action='store_true');compare(p.parse_args().authorized)


def outward(value,upper=False,digits=12):
    scale=10**digits;n=value.numerator*scale;den=value.denominator
    q=-((-n)//den) if upper else n//den
    sign='-' if q<0 else '';a,b=divmod(abs(q),scale)
    return f'{sign}{a}.{b:0{digits}d}'


def output_checks(bounds):
    import hashlib
    from inputs import PROJECT
    folder=RES/'r10b/out';tab=pd.read_csv(folder/'bounds.csv',dtype=str,keep_default_na=False)
    assert tuple(tab.measure)==FIELDS and len(tab)==6
    for row in tab.itertuples():
        value=bounds[row.measure]
        assert row.lower==outward(value.lower) and row.upper==outward(value.upper,True)
        if row.measure.startswith('C_'):
            status=target_status(value)
            assert row.status=={'empirical_upper_witness':'witness','excluded_in_fixed_class':'excluded','unresolved':'open'}[status]
    reg=pd.read_csv(folder/'register.csv',dtype=str)
    assert len(reg)==1 and reg.iloc[0].to_dict()==dict(id='R10B',period='T2019',h='22',attempts='1',pairs='1',numbers='12',kind='diagnostic')
    own=pd.read_csv(HERE/'INPUTS.csv',dtype=str);pred=own[own.kind.eq('forecast')].copy();pred['j']=pd.to_numeric(pred.position).astype(np.int64);pred=pred.sort_values('j')
    raw=pd.read_csv(folder/'inputs.csv',dtype=str);assert len(raw)==1053
    assert raw.j.astype(np.int64).to_list()==list(range(1053))
    assert raw.sha.to_list()==pred.sha256.to_list() and raw.n.eq('4284').all()
    inv=pd.read_csv(RES/'inventory.csv',dtype=str);assert raw.rule.to_list()==inv.pravilo.to_list()
    assert raw.date_max.eq(pd.read_csv(HERE/'LABELS.csv',usecols=['date']).date.max()).all()
    b=own[own.kind.eq('BARS_S02_P000')].copy();b['ticker']=b.source.map(lambda x:__import__('pathlib').Path(x).stem);b=b.set_index('ticker').sort_index()
    actual=pd.read_csv(folder/'bars.csv',dtype=str).set_index('ticker').sort_index()
    pd.testing.assert_index_equal(b.index,actual.index)
    assert b.sha256.to_list()==actual.sha.to_list();assert pd.to_numeric(b.rows).astype(np.int64).to_list()==actual.n.astype(np.int64).to_list()
    manifest=pd.read_csv(folder/'manifest.csv',dtype=str);assert not manifest.path.duplicated().any()
    allowed={str((folder/name).relative_to(PROJECT)) for name in ['bars.csv','bounds.csv','certificate.json','inputs.csv','labels.csv','register.csv','tests.txt']}
    allowed.add('docs/plany/gibrid/g006/reserve/R10B.md')
    checked=[];skipped=[]
    for row in manifest.itertuples():
        if row.path.endswith('.py') and row.path.startswith('docs/plany/gibrid/g006/reserve/r10b/'):
            skipped.append(row.path);continue # Explicit no-reading-author-implementation instruction.
        assert row.path in allowed,'Manifest path outside authorized artifact list'
        assert hashlib.sha256((PROJECT/row.path).read_bytes()).hexdigest()==row.sha256
        checked.append(row.path)
    assert set(checked)==allowed
    result=dict(printed_bounds_outward=12,registry_attempts=1,registry_pairs=1,registry_numbers=12,forecast_input_records=1053,bar_input_records=17,artifact_hashes=len(checked),implementation_hashes_not_read=len(skipped))
    (HERE/'OUTPUTS_CHECK.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':_entry()
