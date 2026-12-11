"""Execute final small CHECK + saved-only genuine-wave audit; never rerun rich policies."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from c104_artifacts import canonical,durable_json,file_sha

ROOT=Path(__file__).resolve().parents[4]
BASE=Path(__file__).parent
TESTS=('test_c110_research.py','test_c110_integration.py','test_c110_contract_edges.py','test_c110_saved_models.py')
VALIDATOR_CHANGES={f'docs/plany/diap/krugi/{name}' for name in (
 'c110_saved_trace.py','c110_independent_saved.py','c110_independent_saved_source.py',
 'c110_independent_saved_models.py','c110_independent_saved_trace.py','c110_independent_stage.py','c110_independent_provenance.py')}
VALIDATOR_CHANGES.add('tests/diap/test_c110_integration.py')


def wave_bindings(root):
    old=json.loads((root/'small_authorization.json').read_text())['code_sha256'];changed={}
    for path,before in old.items():
        after=file_sha(ROOT/path)
        if before!=after:
            if path not in VALIDATOR_CHANGES:raise ValueError('scientific producer changed since genuine wave: '+path)
            changed[path]=dict(wave_sha256=before,current_sha256=after,scope='saved-witness/proof/test only')
    return changed


def integer_audit(out):
    from c110_independent_compare import inventory,table
    root,values=inventory(out);count=large=bits=0
    def walk(value):
        nonlocal large,bits
        if isinstance(value,dict):
            for item in value.values():walk(item)
        elif isinstance(value,list):
            for item in value:walk(item)
        elif isinstance(value,bool) or isinstance(value,float):raise ValueError('noninteger model core')
        elif isinstance(value,int):
            bits=max(bits,abs(value).bit_length());large+=int(abs(value)>=2**63)
    for name,manifest in values.items():
        if name.startswith('control') or name.endswith('3'):continue
        models=table(root,manifest['views']['primary'],'model_states')
        for value in models.model_json:
            model=json.loads(value)
            if model is not None:
                if json.loads(json.dumps(model))!=model:raise ValueError('model JSON integer loss')
                walk(model);count+=2 if name.endswith('1') else 1
    if count!=42:raise ValueError('genuine42 scientific head/moment models required')
    return dict(models=count,integer_occurrences_ge2pow63=large,max_integer_bits=bits,json_lossless=True)


def saved_wave(root):
    from c110_reproduce import verify_artifacts
    from c110_independent_saved import verify
    from c110_independent_compare import compare
    wave=json.loads((root/'wave_PASS.json').read_text())
    if wave.get('status')!='PASS' or wave.get('actual_market_reads')!=0:raise ValueError('completed GENERATED positive wave required')
    changed=wave_bindings(root)
    result=dict(author=verify_artifacts(root/'author'),independent=verify(root/'independent'),matching=compare(root/'independent',root/'author'))
    result['integer_audit']={role:integer_audit(root/role) for role in ('author','independent')}
    result['post_wave_validator_changes']=changed;result['wave_pass_sha256']=file_sha(root/'wave_PASS.json')
    result['policy_refits']=0;result['rich_producer_reruns']=0
    return result


def run(rich,out,proof_path):
    from c110_independent_provenance import bindings,FACTS,environment
    from c110_provenance import contracts
    out,proof_path=Path(out),Path(proof_path)
    if out.exists() or proof_path.exists():raise FileExistsError('exclusive CHECK out and proof required')
    before=bindings();out.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-m','pytest',*[f'tests/diap/{name}' for name in TESTS],'-q']
    durable_json(out/'CHECK_START.json',dict(command=command,actual_market_reads=0,rich_producer_reruns=0))
    started=time.monotonic();completed=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    (out/'stdout.log').write_text(completed.stdout);(out/'stderr.log').write_text(completed.stderr)
    check=dict(command=command,returncode=completed.returncode,stdout=completed.stdout,stderr=completed.stderr,elapsed_seconds=time.monotonic()-started)
    if completed.returncode:
        durable_json(out/'CHECK_ERROR.json',check);raise RuntimeError('final synthetic CHECK failed')
    result=saved_wave(Path(rich));durable_json(out/'saved_wave.json',result)
    if before!=bindings():raise ValueError('source/test changed during final CHECK')
    facts={str(p.relative_to(ROOT)):file_sha(p) for p in contracts()};facts.update({p:file_sha(ROOT/p) for p in FACTS})
    proof=dict(status='PASS',check=check,code_sha256=before,contract_sha256=facts,environment=environment(),
        card_sha256=file_sha(ROOT/FACTS[0]),genuine_wave=dict(path=str(Path(rich)),sha256=file_sha(Path(rich)/'wave_PASS.json')),
        saved_check=dict(path=str(out/'saved_wave.json'),sha256=file_sha(out/'saved_wave.json')),
        actual_market_reads=0,rich_producer_reruns=0,post_wave_validator_changes=result['post_wave_validator_changes'])
    durable_json(proof_path,proof);durable_json(out/'CHECK_PASS.json',dict(status='PASS',proof_sha256=file_sha(proof_path),elapsed_seconds=time.monotonic()-started))
    return dict(status='PASS',proof_sha256=file_sha(proof_path),code_bindings=len(before),saved_wave=result)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('rich','out','proof'):parser.add_argument('--'+key,required=True)
    args=parser.parse_args(argv);print(canonical(run(args.rich,args.out,args.proof)))


if __name__=='__main__':main()
