"""Bounded end-to-end NUM synthetic archive; no historical entry point."""
import time,resource,sys,hashlib,json,gzip
from pathlib import Path
from fractions import Fraction as F
from numeric import canonical,digest,enclosure,real
from real import mean
from models import coarse,loading,training
from archive import day,Archive,verify_archive,verify_reference,FILES,NAMES
from certificates import POLICIES
from provenance import freeze_objects,compare
from test_num import inputs,rows
HERE=Path(__file__).resolve().parent

def run():
    start=time.perf_counter();cpu=time.process_time()
    initial=HERE/'SYNTHETIC_EXPORT_01'
    verify_archive(initial)
    with gzip.open(initial/'provenance.jsonl.gz','rt') as f:
        old_records=[json.loads(line) for line in f]
    oldlock=freeze_objects([(r['key'],r['old_sha256']) for r in old_records])
    old_seal=hashlib.sha256((initial/'FREEZE.json').read_bytes()).hexdigest()
    B,X,mu,z=inputs();branch='SYNTHETIC';block='q';cut='2015-04-01'
    model,fit=coarse(rows());loads={};betas=[]
    for channel in ('S','M','F'):
        loads[channel],beta=loading(rows(),channel)
        if channel=='S':betas=[beta]*17
    beta_G=enclosure(mean(betas))
    model_records=[];training_records=[]
    for ticker in NAMES:
        model_records.append(dict(branch=branch,block=block,cut=cut,ticker=ticker,
                                  coarse=model,loadings=loads,beta_G=beta_G))
        samples=[]
        for i in range(24):
            samples.append(dict(branch=branch,source_block='old',s='2015-01-01',
                v=f'2015-02-{i+1:02d}',received=f'2015-02-{i+2:02d}',ticker=ticker,
                target_idx=i,block_cut='2015-01-01',block_stop='2015-04-01',valid=True,T_ready=True))
        for method in ('coarse','S','M','F'):
            record=training(samples,cut,method!='coarse')
            record.update(branch=branch,block=block,cut=cut,ticker=ticker,model=method)
            training_records.append(record)
    daily_records=[];certs=[];geometries=[];provenance=[]
    proof_registry={};day_records={}
    for s,raw,ready in [('2015-04-01','2015-03-31',False),('2015-04-02','2015-04-01',True),('2015-04-03','2015-04-02',True)]:
        scores={p:[F(((i*7+j)%17),17) for i in range(17)] for j,p in enumerate(POLICIES)}
        d,c,g,p=day(branch,block,cut,s,B,X,mu,scores,raw,dict(D=ready,U=ready,S=ready),proof_registry=proof_registry)
        day_records[(branch,block,s)]=d
        for record in c:verify_reference(d,record,day_records)
        daily_records.append(d);certs+=c;geometries.append(g);provenance+=p
    for p in provenance:
        p['reproduced_sha256']=p['old_sha256']
        p['old_sha256']=oldlock[tuple(p['key'])]
    compare(oldlock,provenance)
    data={'models':model_records,'training':training_records,'daily':daily_records,
          'certificates':certs,'geometry':geometries,'provenance':provenance}
    def key(kind,r):
        if kind in ('models','training'):
            out=[r[k] for k in ('branch','block','cut','ticker')]
            return out+[r['model']] if kind=='training' else out
        if kind=='provenance':return r['key']
        out=[r[k] for k in ('branch','block','s')]
        return out+[r['policy']] if kind=='certificates' else out
    expected={kind:[key(kind,r) for r in records] for kind,records in data.items()}
    # Exact expected composition fixed before the first archive write.
    archive=Archive(HERE/'SYNTHETIC_EXPORT_05',expected)
    for kind in FILES:
        for row in data[kind]:archive.write(kind,key(kind,row),row)
    manifest=archive.seal();verify_archive(archive.path)
    counts={k:len(v) for k,v in data.items()}
    proof_counts=[len(r['proofs']) for r in daily_records]
    report={'status':'PASS_SYNTHETIC_EXPORT','history_opened':0,'E_opened':0,
            'cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,
            'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
            'counts':counts,'proofs_per_day':proof_counts,
            'compressed_bytes':sum(r['bytes'] for r in manifest.values()),
            'max_compressed_certificate_bytes_per_row':manifest['certificates']['bytes']/max(1,len(certs)),
            'forecast_historical_resources':'not measured; synthetic sample is not a bound',
            'unique_proof_references':sum(proof_counts),
            'certificate_references':len(certs),'source':'artificial Python values only','initial_synthetic_seal_sha256':old_seal,
            'source_frozen_before_repeat':True,
            'storage_rule':'one content-addressed proof per day and precision, SHA-checked'}
    (HERE/'RESOURCE_SYNTHETIC_05.json').write_bytes(canonical(report))
    print(json.dumps(report,indent=2))
if __name__=='__main__':run()
