"""Output-only S-A audit. Never loads history, E or the peer implementation."""
from pathlib import Path
import datetime as dt
import gzip, hashlib, json
from collections import Counter
BASE = Path(__file__).resolve().parent
PEER = BASE.parents[3] / 'checks/r22/historical_S_run1'

def sha(p):
    assert p.is_file() and not p.is_symlink(), str(p)
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(s) for s in f]

def project(row, cut, role):
    r = dict(row)
    morning = (dt.date.fromisoformat(r['s']) - dt.timedelta(days=1)).isoformat()
    assert r['source_cut'] == (morning if role == 'author' else cut)
    r['raw_source_cut'] = r['source_cut']
    r['source_cut'], r['fit_cut'] = morning, cut
    return r

def synthetic():
    for s in ['2015-01-01', '2015-01-03', '2015-02-01']:
        morning = (dt.date.fromisoformat(s)-dt.timedelta(days=1)).isoformat()
        for role, raw in [('author', morning), ('independent', '2015-01-01')]:
            good = {'s':s,'source_cut':raw}
            assert project(good,'2015-01-01',role)['source_cut'] == morning
            bad = dict(good,source_cut='2014-12-30')
            try:
                project(bad,'2015-01-01',role)
            except AssertionError:
                pass
            else:
                raise AssertionError('mutated raw date accepted')
    return 12

def main():
    out = BASE/'S_A_DIRECT_02'
    assert not out.exists(), 'No overwriting'
    out.mkdir()
    report = {'synthetic_checks':synthetic(),'E_opened':0,'history_opened':0,
              'peer_code_read':False,'blocks':[],'differences':Counter(),'first_examples':[]}
    # All declared output hashes are checked before any gzip decoding.
    frozen = PEER/'FROZEN_OWN.json'
    assert sha(frozen)=='65a96f42241b409b31851440500dda90e9c8398483043dc01e67319539bc6b60'
    lock=json.loads(frozen.read_text())
    for name,digest in lock['files'].items():
        parts=Path(name).parts
        assert (len(parts)==2 and parts[0] in ('E2016','E2018') and Path(name).suffix in ('.gz','.json')) or name in ('INPUT_HELPER_PROVENANCE.json','INPUT_SIGNATURES.json')
        assert sha(PEER/name)==digest
    report['peer_output_hashes']=len(lock['files'])
    configs=[('E2016','own_S_E2016_04','3d33e0db1e58d9bb37c65a4506076160ca993449d9bc1c3819912e075f1d81ee'),('E2018','own_S_E2018_03','a8cf30eb7609236756ac6ee02320c8c5f26f79b2cbb405cbc4e11aec0b76015b')]
    for branch,folder,digest in configs:
        root=BASE/folder
        assert sha(root/'OWN_FINAL_FREEZE.json')==digest
        ownlock=json.loads((root/'OWN_FINAL_FREEZE.json').read_text())
        for name,value in ownlock['files'].items():
            assert len(Path(name).parts)==1
            assert sha(root/name)==value
    def compare(kind,key,a,b):
        if a!=b:
            report['differences'][kind]+=1
            if len(report['first_examples'])<20:
                report['first_examples'].append({'kind':kind,'key':key,'author':a,'independent':b})
    projections={}
    for branch,folder,_ in configs:
        root=BASE/folder
        seals=json.loads((root/'block_seal.json').read_text())['blocks']
        for block in seals:
            name=block['block'];cut=block['cut'];stop=block['stop']
            peer_manifest=json.loads((PEER/branch/f'BLOCK_MANIFEST_{branch}_{name}.json').read_text())
            assert (peer_manifest['cut'],peer_manifest['stop'])==(cut,stop)
            for k,day in [('counters_at_fit',cut),('counters_at_end',stop)]:
                assert block[k]['source_calls']==(dt.date.fromisoformat(day)-dt.date(2014,1,1)).days
            assert block['source_cut']==(dt.date.fromisoformat(stop)-dt.timedelta(days=1)).isoformat()
            stats={'branch':branch,'block':name,'cut':cut,'stop':stop}
            for kind in ('issuance','labels'):
                file=f'{kind}_{branch}_{name}.jsonl.gz'
                a=read(root/file);b=read(PEER/branch/file)
                key=lambda r:(r['ticker'],r['s'])
                ad={key(r):r for r in a};bd={key(r):r for r in b}
                assert len(ad)==len(a) and len(bd)==len(b)
                compare(kind+'_keys',[branch,name],sorted(ad),sorted(bd))
                streams={}
                for role,rows in [('author',a),('independent',b)]:
                    h=hashlib.sha256()
                    for row in rows:
                        if kind=='issuance':
                            p=project(row,cut,role)
                            p['input_sha256']=sha(root/file) if role=='author' else lock['files'][str(Path(branch)/file)]
                            p['implementation']=role
                            h.update((json.dumps(p,sort_keys=True,separators=(',',':'))+'\n').encode())
                    streams[role]=h.hexdigest() if kind=='issuance' else None
                for k in sorted(ad.keys() & bd.keys()):
                    x,y=ad[k],bd[k]
                    if kind=='issuance':
                        x=project(x,cut,'author');y=project(y,cut,'independent')
                        x.pop('raw_source_cut');y.pop('raw_source_cut')
                    else:
                        x=dict(x);y=dict(y)
                        status=x.pop('status');x.pop('reason')
                        x['status']=status;y['status']=y.pop('reason')
                    compare(kind,[branch,name,*k],x,y)
                stats[kind]=len(a)
                if kind=='issuance':projections[branch+'_'+name]=streams
            ap=read(root/f'parameters_{branch}_{name}.jsonl.gz')
            bp=read(PEER/branch/f'parameters_{branch}_{name}.jsonl.gz')
            assert len(ap)==len(bp)==17
            for row in ap:
                assert row['cut']==cut
                assert row['last_tp'] is None or row['last_tp']<cut
            if name=='2015Q1':
                assert all(not r['ready'] and r['training_rows']==r['distinct']==0 and r['last_tp'] is None for r in ap)
                assert all(r['cut']==cut and r['coarse']['cold'] and r['coarse']['n']==0 and r['loadings']['n']==0 for r in bp)
                assert not (root/f'residuals_{branch}_{name}.jsonl.gz').exists()
                assert read(PEER/branch/f'residuals_{branch}_{name}.jsonl.gz')==[]
                rows=read(root/f'issuance_{branch}_{name}.jsonl.gz')
                assert all(not any(r[k] for k in ('ready_D','ready_S','ready_U')) and r['mu_old']==r['B'] and all(float.fromhex(v)==({'B':0,'X':1}.get(k,.5)) for k,v in r['pi'].items()) for r in rows)
                stats['cold_residual_omission_verified']=True
            report['blocks'].append(stats)
    report['differences']=dict(report['differences'])
    report['status']='PASS_COMMON_FIELDS_S_A' if not report['differences'] else 'FAIL'
    report['numeric_parameter_interval_comparison']='NOT_YET_EXPORTED_NOT_A_PASS'
    report['raw_source_cut_original_status']='FAIL_PRESERVED'
    report['issuance_rows']=sum(r['issuance'] for r in report['blocks'])
    report['labels_rows']=sum(r['labels'] for r in report['blocks'])
    (out/'PROJECTION_SHA.json').write_text(json.dumps(projections,indent=2)+'\n')
    (out/'RESULT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
