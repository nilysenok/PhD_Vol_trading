"""Only sealed own outputs, projected keys/signatures; no numerical replay."""
import gzip,json,re
from pathlib import Path
from plan import BASE,SOURCES,KINDS,FIELDS,expected_blocks,object_types
from safeio import verify,read,sha,canonical,hexsha
HERE=Path(__file__).resolve().parent

def run():
    output=HERE/'OWN_OBJECTS_01'
    assert not output.exists()
    sources=[]
    # Verify both top-level freezes and every declared file before decoding streams.
    for branch,folder,expected in SOURCES:
        root=BASE/'history/optimized'/folder
        freeze=json.loads(verify(root/'OWN_FINAL_FREEZE.json',expected,root))
        assert freeze['E_opened']==0
        for name,digest in freeze['files'].items():
            assert re.fullmatch(r'[A-Za-z0-9_]+\.(json|jsonl.gz)',name)
            verify(root/name,hexsha(digest),root)
        seal=json.loads(verify(root/'block_seal.json',freeze['block_seal_sha256'],root))
        assert [b['block'] for b in seal['blocks']]==expected_blocks(branch)
        sources.append((branch,root,expected,freeze,seal))
    rows=[];streams=[];objects=[];schemas={};missing=[]
    for branch,root,freeze_sha,freeze,seal in sources:
        for block in seal['blocks']:
            name=block['block'];cut=block['cut'];skeys=set();paramkeys=set()
            bykind={r['kind']:r for r in block['streams']}
            assert set(bykind)<=set(KINDS)
            for kind in KINDS:
                filename=f'{kind}_{branch}_{name}.jsonl.gz'
                if kind not in bykind:
                    assert kind=='residuals' and name=='2015Q1'
                    assert filename not in freeze['files']
                    missing.append({'branch':branch,'block':name,'kind':kind,'reason':'cold_no_saved_object'})
                    continue
                meta=bykind[kind]
                raw=verify(root/filename,meta['sha256'],root)
                assert freeze['files'][filename]==meta['sha256']
                decoded=gzip.decompress(raw);assert sha(decoded)==meta['logical_sha256']
                records=decoded.splitlines();assert len(records)==meta['rows']
                seen=set()
                for line in records:
                    record=json.loads(line)
                    schemas.setdefault(kind,set()).update(record.keys())
                    # No value outside this explicitly permitted projection is accessed.
                    r={k:record[k] for k in FIELDS[kind] if k in record}
                    assert r.get('branch',branch)==branch and r.get('block',name)==name
                    if kind=='parameters':
                        assert r['cut']==cut
                        key=[branch,name,cut,r['ticker']];paramkeys.add(r['ticker'])
                    elif kind in ('issuance','labels'):
                        key=[branch,name,r['s'],r['ticker']]
                        assert cut<=r['s']<block['stop']
                        if kind=='issuance':skeys.add(tuple(key))
                    else:
                        key=[branch,name,r['s']]+([r['rule']] if kind=='residuals' else [])
                    assert tuple(key) not in seen;seen.add(tuple(key))
                    rows.append({'kind':kind,'key':key,'source_stream_sha256':meta['sha256']})
                    for purpose in object_types(kind):
                        field={'coarse_coefficients':'coefficient_sha256','score':'score_sha256','certificate':'certificate_sha256'}[purpose]
                        digest=r.get(field)
                        status='saved' if digest is not None else 'not_saved_cold' if kind=='parameters' and not r['ready'] else 'MISSING'
                        assert status!='MISSING',(key,purpose)
                        if digest is not None:hexsha(digest)
                        objects.append(dict(key=key+[purpose],old_sha256=digest,status=status,
                                            source_stream_sha256=meta['sha256']))
                streams.append(dict(branch=branch,block=name,kind=kind,rows=len(records),
                                    physical_sha256=meta['sha256'],logical_sha256=meta['logical_sha256'],
                                    source_freeze_sha256=freeze_sha))
            assert len(skeys)==block['keys'] and len(paramkeys)==17
    assert len({tuple(o['key']) for o in objects})==len(objects)
    output.mkdir()
    for name,data in [('keys',rows),('objects',objects),('streams',streams)]:
        with (output/(name+'.jsonl.gz')).open('wb') as handle:
            with gzip.GzipFile(filename='',fileobj=handle,mtime=0,mode='wb') as f:
                for r in data:f.write(canonical(r))
    unavailable=[{'purpose':'loading_coefficients','reason':'not_exported_individually_in_original_parameters'},
                 {'purpose':'mu_ideal_intervals','reason':'not_saved_as_old_numerical_objects'},
                 {'purpose':'projector_full_intervals','reason':'only_hash_recipe_saved_in_original_residuals'}]
    result={'status':'PASS_OWN_METADATA_INVENTORY','streams':len(streams),'projected_keys':len(rows),
            'objects':len(objects),'saved_objects':sum(o['status']=='saved' for o in objects),
            'cold_not_saved':sum(o['status']=='not_saved_cold' for o in objects),
            'cold_stream_omissions':missing,'unavailable':unavailable,
            'schema_names':{k:sorted(v) for k,v in schemas.items()},'historical_replay':0,'E_opened':0,
            'row_keys_have_new_hashes':False,'new_controlled_output_hashes_are_not_old_object_hashes':True}
    (output/'RESULT.json').write_bytes(canonical(result))
    manifest={p.name:sha(p.read_bytes()) for p in sorted(output.iterdir())}
    (output/'FREEZE.json').write_bytes(canonical(manifest));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
