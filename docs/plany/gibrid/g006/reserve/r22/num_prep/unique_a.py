"""Synthetic distinct-A cost and signed reconstruction/streaming candidate."""
from pathlib import Path
import gzip,sys,time,resource,shutil,json
from fractions import Fraction as F
from restore import NUM,check_num,recipe,restore
from safeio import canonical,sha
HERE=Path(__file__).resolve().parent

def compressed(value):
    import io
    b=io.BytesIO()
    with gzip.GzipFile(filename='',fileobj=b,mode='wb',mtime=0) as f:f.write(canonical(value))
    return b.getvalue()

def run():
    free=shutil.disk_usage(HERE).free
    assert free>50*1024**2,'Insufficient working disk for synthetic output'
    check_num();sys.path.insert(0,str(NUM))
    from archive import day,NAMES,verify_reference
    from certificates import POLICIES
    from test_num import inputs
    out=HERE/'SYNTHETIC_UNIQUE_A_01';out.mkdir(exist_ok=False)
    start=time.perf_counter();cpu=time.process_time();samples=[]
    total_full=total_recipe=total_certs=0;proof_digests=[];max_live=0
    for number in (1,2):
        B,X,mu,z=inputs()
        B=[b+number*(i+1)**2*1e-8 for i,b in enumerate(B)]
        X=[x+number*(i%3+1)*1e-5 for i,x in enumerate(X)]
        mu=[m+number*(i%5)*1e-6 for i,m in enumerate(mu)]
        scores={p:[F((7*i+j)%17,17) for i in range(17)] for j,p in enumerate(POLICIES)}
        s=f'2015-04-0{number+1}';raw=f'2015-04-0{number}'
        one_cpu=time.process_time()
        d,certs,g,old=day('SYNTHETIC','UNIQUE_A','2015-04-01',s,B,X,mu,scores,raw,dict(D=True,U=True,S=True))
        assert len(d['proofs'])==1
        proof_sha,proof=next(iter(d['proofs'].items()));proof_digests.append(proof_sha)
        for c in certs:verify_reference(d,c)
        signed=recipe(B,X,mu,NAMES,proof['precision'],proof,['SYNTHETIC','UNIQUE_A',s])
        restore_start=time.process_time();rebuilt=restore(signed);restore_cpu=time.process_time()-restore_start
        assert canonical(rebuilt)==canonical(proof)
        full=compressed(proof);small=compressed(signed);cert_bytes=compressed(certs)
        total_full+=len(full);total_recipe+=len(small);total_certs+=len(cert_bytes)
        # Artificial full versions retained to permit independent byte-level checks.
        for kind,data in [('proof',full),('recipe',small),('certificates',cert_bytes)]:
            (out/f'day{number}_{kind}.json.gz').write_bytes(data)
        max_live=max(max_live,len(full)+len(small)+len(cert_bytes))
        samples.append(dict(day_key=['SYNTHETIC','UNIQUE_A',s],proof_sha256=proof_sha,
                            portable_A_sha=proof['portable_A_sha'],proof_bytes=len(full),
                            recipe_bytes=len(small),certificate_bytes=len(cert_bytes),
                            restore_cpu_seconds=restore_cpu,total_day_cpu_seconds=time.process_time()-one_cpu,
                            certificates=len(certs)))
        # No cumulative daily matrices retained beyond the small signed samples.
    assert len(set(proof_digests))==2
    report={'status':'PASS_SYNTHETIC_DISTINCT_A_RESTORATION','days':2,'unique_A':2,
            'samples':samples,'compressed_full_proofs_bytes':total_full,
            'compressed_recipe_bytes':total_recipe,'compressed_certificate_bytes':total_certs,
            'streaming_candidate_peak_compressed_day_bytes':max_live,
            'cpu_seconds':time.process_time()-cpu,'wall_seconds':time.perf_counter()-start,
            'rss_peak_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
            'working_disk_free_before_bytes':free,'E_opened':0,'historical_replay':0,
            'candidate_not_historical_contract_change':True,'num_code_sha256':check_num()}
    (out/'RESULT.json').write_bytes(canonical(report))
    manifest={p.name:sha(p.read_bytes()) for p in sorted(out.iterdir())}
    (out/'FREEZE.json').write_bytes(canonical(manifest));print(json.dumps(report,indent=2))
if __name__=='__main__':run()
