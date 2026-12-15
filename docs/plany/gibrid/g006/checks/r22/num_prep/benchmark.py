"""Synthetic storage/reconstruction costs; metadata-only scale illustration."""
from pathlib import Path
import gzip
import hashlib
import json
import resource
import shutil
import sys
import time
from adapter import Store,KINDS,record_key,canonical,digest,sha,Stop
from artificial import make,verify_num

HERE=Path(__file__).resolve().parent


def signature_rows(blocks):
    signatures={}
    for payload in blocks:
        for kind in KINDS:
            for row in payload[kind]:
                key=canonical(record_key(kind,row)).decode().rstrip('\n')
                value=digest(row)
                if key in signatures and signatures[key]!=value:
                    raise Stop('conflicting row in synthetic signature recipe')
                signatures[key]=value
    return signatures


def run(out):
    out=Path(out).resolve()
    if HERE not in out.parents:
        raise Stop('local artificial resource output only')
    if out.exists():
        raise Stop('do not replace synthetic resources')
    free=shutil.disk_usage(HERE).free
    if free<20*1024*1024:
        raise Stop('insufficient disk even for small synthetic capsule')
    out.mkdir();start=time.process_time();wall=time.monotonic()
    blocks,pin=make()
    store=Store(out/'capsules',pin)
    transport_start=time.process_time();result=store.run(blocks)
    transport_cpu=time.process_time()-transport_start
    objects=list((store.path/'objects').glob('*.json.gz'))
    unique_bytes=sum(p.stat().st_size for p in objects)
    baseline=gzip.compress(b''.join(canonical(r) for b in blocks for r in b['geometry']),mtime=0)
    capsules=sum(p.stat().st_size for p in store.path.glob('BLOCK_*_geometry.jsonl.gz'))
    signature=signature_rows(blocks)
    data=b''.join(canonical(dict(key=json.loads(k),sha256=v)) for k,v in sorted(signature.items()))
    (out/'SIGNATURES_SYNTHETIC.jsonl.gz').write_bytes(gzip.compress(data,mtime=0))
    second,_=make()
    if signature_rows(second)!=signature:
        raise Stop('signed row reconstruction differs')
    # Benchmark a genuinely new synthetic A, and the same proof already verified.
    sys.path.insert(0,str(HERE.parent/'num'))
    import rank
    from mpmath import iv
    proof=blocks[2]['geometry'][0]['day_proof']
    inputs=proof['inputs']
    b,x,mu=[[float.fromhex(row[j]) for row in inputs] for j in [1,2,3]]
    iv.dps=96
    timer=time.process_time()
    for _ in range(5):
        rank.build(b,x,mu)
    unique_cpu=(time.process_time()-timer)/5
    cached=store.object(objects[0].name[:-8])
    cache={digest(cached):cached};key=digest(cached)
    timer=time.process_time()
    for _ in range(1000):
        if cache[key] is not cached:
            raise Stop('invalid proof cache')
    cache_cpu=(time.process_time()-timer)/1000
    inventory=HERE/'own_inventory1'
    for name,value in json.loads((inventory/'FREEZE.json').read_text())['files'].items():
        if sha(inventory/name)!=value:
            raise Stop('own metadata inventory changed')
    meta=json.loads((inventory/'SUMMARY.json').read_text())
    num=HERE.parent/'num/synthetic_final6'
    cert_per=(num/'certificates.jsonl.gz').stat().st_size/22
    proof_per=unique_bytes/len(objects)
    rough=int(cert_per*meta['certificate_keys']+proof_per*meta['unique_A'])
    value=dict(status='PASS_ARTIFICIAL_PREP_RESOURCE',artificial_blocks=4,
        unique_A_objects=result['unique_objects'],active_days=3,
        unshared_geometry_gzip=len(baseline),shared_objects_gzip=unique_bytes,
        linked_geometry_capsules_gzip=capsules,
        combined_shared_geometry_bytes=unique_bytes+capsules,
        signature_archive_bytes=(out/'SIGNATURES_SYNTHETIC.jsonl.gz').stat().st_size,
        signature_rows=len(signature),signature_reconstruction_exact=True,
        unique_A_cpu_seconds=unique_cpu,cached_lookup_cpu_seconds=cache_cpu,
        adapter_cpu_seconds=transport_cpu,total_cpu_seconds=time.process_time()-start,
        total_wall_seconds=time.monotonic()-wall,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        free_bytes_before=free,free_bytes_after=shutil.disk_usage(HERE).free,
        own_old_ready_dates=meta['ready_dates'],own_old_unique_A=meta['unique_A'],
        illustrative_certificate_plus_A_bytes_per_side=rough,
        illustration_not_bound=True,history_replayed=False,E_openings=0)
    (out/'RESOURCE.json').write_text(json.dumps(value,indent=2))
    (out/'FREEZE.json').write_text(json.dumps(dict(files={str(p.relative_to(out)):sha(p)
        for p in sorted(out.rglob('*')) if p.is_file()}),indent=2))
    verify_num()
    print(json.dumps(value,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    args=parser.parse_args();run(args.out)
