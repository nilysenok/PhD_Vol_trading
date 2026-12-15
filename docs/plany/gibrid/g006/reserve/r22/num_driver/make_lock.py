"""Freeze route and own PREP/source metadata only; never opens source rows."""
import argparse,hashlib,json
from datetime import date
from bootstrap import HERE,ROOT,PREP,canonical,digest,own_dependencies,prep_metadata
from adapter import SOURCE,COMMON,AUTH_SHA,SOURCE_LOCK_SHA
from sinks import official_blocks

def run(revision):
    own,objects,streams=prep_metadata()
    plan=[]
    for branch in ('E2016','E2018'):
        final=int(branch[1:])
        for block in official_blocks(branch):
            if 'Q' in block:
                year,q=map(int,block.split('Q'));cut=date(year,3*q-2,1)
                stop=date(year+1,1,1) if q==4 else date(year,3*q+1,1)
            else:cut=date(final,1,1);stop=date(final+1,1,1)
            plan.append({'branch':branch,'block':block,'cut':cut.isoformat(),'stop':stop.isoformat()})
    inputs={'official_blocks':plan,'source':{'path':SOURCE,'fields':['ticker','date','rv'],
              'bounds':['2014-01-01..2016-12-31','2014-01-01..2018-12-31'],
              'normalized_common_sha256':COMMON,'S_auth_sha256':AUTH_SHA,'source_lock_sha256':SOURCE_LOCK_SHA},
            'prep_code_input_lock_sha256':hashlib.sha256((PREP/'FINAL_CODE_INPUT_LOCK.json').read_bytes()).hexdigest(),
            'prep_objects_sha256':hashlib.sha256(objects).hexdigest(),'prep_streams_sha256':hashlib.sha256(streams).hexdigest(),
            'historical_permission':False,'stage':'NUM_DRIVER_PREPARATION_ONLY'}
    path=HERE/'INPUT_LOCK.json'
    if path.exists():assert path.read_bytes()==canonical(inputs)
    else:path.write_bytes(canonical(inputs))
    code={'code':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))},
          'dependencies':own_dependencies(),'official_blocks_sha256':digest(plan),
          'input_lock_sha256':digest(inputs),'revision':revision,
          'historical_permission':False,'E_opened':0}
    target=HERE/f'CODE_{revision}.json';assert not target.exists()
    assert all(len(p.read_text().splitlines())<=250 for p in HERE.glob('*.py'))
    target.write_bytes(canonical(code))
    print(json.dumps({'code_path':str(target),'code_sha256':digest(code),'input_path':str(path),'input_sha256':digest(inputs)},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--revision',required=True);run(p.parse_args().revision)
