"""Post-release compact/description audit authorized with the fixed deep check."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .deep_verify_gate import D,V,P,RECEIPT_SHA,digest
from .deep_verify_losses import close
from .deep_compact_math import moments,target_carrier

C=D/'deep_840_A1/compact_report'
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')


def csv_rows(name):
    with (C/name).open(newline='') as stream:return list(csv.DictReader(stream))


def run():
    assert json.loads((V/'deep_actual_validation.json').read_text())['passed'] is True
    assert digest(P/'DEEP_RECEIPT.json')==RECEIPT_SHA
    receipt=json.loads((P/'DEEP_RECEIPT.json').read_text());binding=json.loads((C/'COMPACT_INPUTS.json').read_text())
    assert binding['deep_receipt_sha256']==RECEIPT_SHA and binding['local_large_outputs_sha256']==receipt['outputs_sha256']
    for name,value in receipt['outputs_sha256'].items():assert digest(P/name)==value
    for name,row in binding['outputs'].items():assert digest(C/name)==row['sha256'] and (C/name).stat().st_size==row['bytes']
    summary=json.loads((P/'summary.json').read_text())
    rows=csv_rows('transfer.csv');assert len(rows)==len(summary['transfer'])==324
    for row,expected in zip(rows,summary['transfer']):
        for k,value in expected.items():
            if k in ('ordinary','profile','scale','linear_gain','convex_cost'):close(float(row[k]),value)
            else:assert row[k]==str(value)
    assert json.loads((C/'concentration.json').read_text())==summary['concentration']
    events=target_carrier(summary);actual=csv_rows('target_episodes.csv');assert len(actual)==len(events)==25344
    for row,expected in zip(actual,events):assert row=={k:str(v) for k,v in expected.items()}
    assert sum(r['horizons']=='1|5|22' for r in events)==18918
    assert sum(r['h1_members']+r['h5_members']+r['h22_members'] for r in events)==68382
    name_rows=csv_rows('name_gain.csv');index=0;outer=json.loads((C/'outer_mechanism.json').read_text());outer_data={}
    for key in receipt['keys']:
        data=json.loads((P/(key+'.json')).read_text());branch,block,h=key.split('_')
        for label,row in data['contrasts'].items():
            arrays={field:np.asarray(row['cells'][field]) for field in ('gain','linear_gain','convex_cost')}
            for i,name in enumerate(NAMES):
                got=name_rows[index];index+=1
                assert (got['branch'],got['block'],int(got['h']),got['contrast'],got['name'])==(branch,block,int(h),label,name)
                for field,array in arrays.items():close(float(got[field]),sum(array[:,i]))
        if 'Q' not in block:
            reported=next(r for r in outer['moments'] if r['branch']==branch and r['h']==int(h))
            moments(data,reported);outer_data[(branch,int(h))]=data
    assert index==len(name_rows)==2754
    for branch in ('full','T2019'):
        data=outer_data[(branch,1)];source=outer['source'][branch]
        for k,f in (('raw_pairs','raw_process_pairs'),('raw_pair_D','raw_process_pair_D'),
                    ('native_teacher_rows','native_teacher_rows'),('native_teacher_origin_days','native_teacher_origin_days')):
            assert source[k]==data['source'][f]
        for k,f in (('count_weighted','count'),('prior_probability','prior_probability')):
            close(source[k],data['stationary']['source'][f])
    claims={}
    for h in (1,5,22):
        data=outer_data[('T2019',h)];clj=data['contrasts']['CLJ'];sh=data['contrasts']['SH']
        total=next(r for r in clj['transfer_rows'] if r['grouping']=='origin')
        assert total['ordinary']>0 and total['profile']>0 and total['scale']>0
        best=min(sh['groups']['target_date'],key=lambda r:(r['ordinary'],r['group']))
        assert best['group']=='2018-04-09'
        expected_origin={1:'2018-04-06',5:'2018-04-02',22:'2018-03-07'}[h]
        records=[r for r in sh['event_records'] if r['target_date']==best['group']]
        assert len(records)==17 and {r['origin'] for r in records}=={expected_origin}
        claims[str(h)]=dict(C_LJ_delta=total['ordinary'],C_LJ_profile=total['profile'],C_LJ_scale=total['scale'],
            SH_best_target=best['group'],SH_best_origin=expected_origin,SH_episode_names=17)
    for name,value in receipt['outputs_sha256'].items():assert digest(P/name)==value
    result=dict(passed=True,scope='POST_RELEASE_FIXED_DEEP_COMPACT_DESCRIPTION_AUDIT',receipt_sha256=RECEIPT_SHA,
        independent_deep_validation_sha256=digest(V/'deep_actual_validation.json'),compact_manifest_sha256=digest(C/'COMPACT_INPUTS.json'),
        compact_outputs_verified=5,transfer_rows=324,concentration_rows=162,name_rows=2754,
        unique_branch_name_target=25344,horizon_members=68382,all3_target_identities=18918,
        all6_outer_mechanisms_independently_reduced=True,description_claims=claims,
        source_raw_reads=0,new_fits=0,new_forecasts=0,final_reads=0)
    (V/'deep_compact_validation.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('PASS compact carriers/outer mechanisms/April09sameevent; no newfit/candidate')


if __name__=='__main__':run()
