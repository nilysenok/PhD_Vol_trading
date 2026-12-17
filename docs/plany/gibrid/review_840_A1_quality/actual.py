"""Root-authorized independent frozen QUALITY replay; never fits or scores new rules."""
from pathlib import Path
from hashlib import sha256
import argparse,csv,json,math,subprocess
from . import reference as R
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;REPO=ROOT.parents[2];DOC=ROOT/'prospective_840_A1';OUT=ROOT/'deep_840_A1/data'
def sha(p):return sha256(p.read_bytes()).hexdigest()
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)
def rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))
def gate():
    lock_path=HERE/'ACTUAL_CHECKER_LOCK.json';lock=json.loads(lock_path.read_text())
    for relative,value in lock['files'].items():
        path=REPO/relative;assert sha(path)==value
        assert subprocess.check_output(['git','show','HEAD:'+relative],cwd=REPO)==path.read_bytes()
    assert subprocess.check_output(['git','show','HEAD:'+str(lock_path.relative_to(REPO))],cwd=REPO)==lock_path.read_bytes()
    auth=DOC/'QUALITY_READ_AUTH.json';signature=HERE/'ACTUAL_QUALITY_SOURCE_REVIEW.json';s=json.loads(signature.read_text());a=json.loads(auth.read_text())
    assert s['quality_auth_sha256']==sha(auth) and s['scope']=='A1_DEV_QUALITY_ONLY'
    assert a['read_allowed'] is True and a['quality_allowed'] is True and a['current_Y_allowed'] is True
    assert a['endpoints']==['2016-12-31','2018-12-31'] and all(a[k] is False for k in ['final_allowed','test2019_allowed','OOS_allowed','significance_allowed','closed_retrain_allowed'])
    for p in (auth,signature,DOC/'QUALITY_CALLER_CODE_LOCK.json',DOC/'QUALITY_REFERENCE_IDENTITY.json'):
        assert subprocess.check_output(['git','show','HEAD:'+str(p.relative_to(REPO))],cwd=REPO)==p.read_bytes()
    receipt=json.loads((OUT/'QUALITY_RECEIPT.json').read_text());assert receipt['scope']==s['scope'] and receipt['ledger_rows']==1080 and receipt['significance_computed']==receipt['final_panels_read']==0
    assert receipt['counter_before']==226166 and receipt['counter_after']==227246
    assert receipt['permit']['quality_auth_sha256']==sha(auth)
    for name,value in receipt['outputs_sha256'].items():assert sha(OUT/name)==value
    assert sha(OUT/'EXPOSURE.jsonl')==receipt['exposure_sha256']
    identity=json.loads((DOC/'QUALITY_REFERENCE_IDENTITY.json').read_text());assert sha(DOC/'QUALITY_REFERENCE_IDENTITY.json')==s['reference_identity_sha256']
    manifest_path=ROOT/'early_840_A1/manifest.json';assert sha(manifest_path)==s['head_manifest_sha256'];heads=json.loads(manifest_path.read_text())['arrays']
    assert len(identity['arrays'])==len(heads)==54 and set(heads)==set(identity['arrays'])
    for key in heads:
        assert sha(ROOT/'early_840_A1'/heads[key]['file'])==heads[key]['sha256']
        for ref in identity['arrays'][key].values():assert sha(ROOT/ref['path'])==ref['sha256']
    head_auth=json.loads((DOC/'HEAD_READ_AUTH.json').read_text());static=json.loads((REPO/head_auth['independent_static_review']).read_text())
    native_path=ROOT/'civil_provider_dev/data/manifest.json';assert sha(native_path)==static['native_manifest_sha256']
    native=json.loads(native_path.read_text())
    assert len(native['records'])==54 and {r['key'] for r in native['records']}==set(heads)
    for r in native['records']:assert sha(native_path.parent/r['file'])==r['sha256']
    return receipt,identity['arrays'],heads

def run():
    receipt,refs,heads=gate()
    from .actual_inputs import load
    ledger=rows(OUT/'ledger.csv');groups=rows(OUT/'groups.csv');days=rows(OUT/'days.csv');decisions=rows(OUT/'decision.csv')
    lookup={(r['branch'],r['block'],int(r['h']),r['rule']):r for r in ledger};assert len(lookup)==len(ledger)==1080
    grouped={};outer_groups={};supports={};checked_groups=0;daily_count=0
    for key in sorted(heads):
        tag,block,text=key.split('_');h=int(text);names,axis,y,forecast=load(ROOT,key,refs[key],heads[key]);stats,gains=R.contributions(y.tolist(),{r:f.tolist() for r,f in forecast.items()})
        grouped.setdefault((tag,h),{})[block]=stats;supports.setdefault((tag,h),{})[block]=heads[key]['actual_support']
        for rule in R.RULES:
            record=lookup[(tag,block,h,rule)]
            for field in ('loss','rmse','mae','n','zeros'):close(record[field],stats[rule][field])
            assert int(record['days'])==len(axis)
            assert record['sha256']==sha256(forecast[rule].astype('<f8').tobytes()).hexdigest()
        if 'Q' in block:continue
        outer_groups[(tag,h)]=gains
        subset=[g for g in groups if g['branch']==tag and g['block']==block and int(g['h'])==h]
        for g in subset:
            rule=g['rule'];i=[str(n) for n in names].index(g['key']) if g['axis']=='ticker' else None
            if i is not None:close(g['dq'],gains[rule][i]);assert int(g['n'])==stats[rule]['counts'][i];checked_groups+=1
            elif g['axis']=='month':
                chosen=[j for j,s in enumerate(axis) if str(s)[:7]==g['key']]
                value=sum((stats[rule]['cells'][j][i]-stats['B']['cells'][j][i])/(17*stats[rule]['counts'][i]) for j in chosen for i in range(17))
                close(g['dq'],value);checked_groups+=1
        for rule in R.RULES:
            for label in ('ticker','month','t'):close(sum(float(g['dq']) for g in subset if g['rule']==rule and g['axis']==label),stats[rule]['loss']-stats['B']['loss'])
        for rule in R.REFS:
            actual=[d for d in days if d['branch']==tag and d['block']==block and int(d['h'])==h and d['control']==rule];assert len(actual)==len(axis)
            for d,date in zip(actual,axis):
                j=list(axis).index(date);assert d['date']==str(date)
                expected=sum((stats[rule]['cells'][j][i]-stats['S840']['cells'][j][i])/(17*stats[rule]['counts'][i]) for i in range(17));close(d['gain'],expected);daily_count+=1
        print('CHECK '+key,flush=True)
    assert len(decisions)==6
    for record in decisions:
        identity=(record['branch'],int(record['h']));outer='2016' if identity[0]=='full' else '2018';table=grouped[identity]
        expected=R.decision(list(table),outer,table,outer_groups[identity],supports[identity])
        for field,value in expected.items():assert int(record[field])==value,(identity,field,record[field],value)
    return dict(passed=True,actual_quality_replay=True,scope='A1_DEV_QUALITY_ONLY',files=54,ledger=1080,decisions=6,admission=sum(int(d['passed']) for d in decisions),ticker_month_groups_verified=checked_groups,t_groups_conservation_only=True,daily_gains_verified=daily_count,primary_receipt_sha256=sha(OUT/'QUALITY_RECEIPT.json'),actual_signature_sha256=sha(HERE/'ACTUAL_QUALITY_SOURCE_REVIEW.json'),new_rules=0,refits=0,final=0,network=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root-authorized',action='store_true');p.add_argument('--check',action='store_true');a=p.parse_args();assert a.root_authorized,'explicit root actual replay only'
    result=run();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'ACTUAL_VALIDATION.json'
    if a.check:assert target.read_bytes()==raw
    else:target.write_bytes(raw)
    print('PASS independent frozen QUALITY replay')
if __name__=='__main__':main()
