"""Saved evidence only. Both role receipts and live authorizations precede comparisons."""
import sys
import time
import resource
import re
from pathlib import Path
from envelope import ROLES, TEMP, HERE, sha, require, KRUGI
from forecast import journal, GIB
from rupture import room
from admission import COORD, check_published, decision
from acceptance import verify_proof
from bridge import compare_pair
from c131_budget import checked_bytes, parse_entry
from c131_generated import _descriptors
from r_inputs import PINS, DIAP


def check_tree(folder, files):
    require(folder.resolve()==folder and folder.is_dir() and TEMP in folder.parents,'private tree')
    actual = {}
    inodes = set()
    for path in folder.rglob('*'):
        require(not path.is_symlink(),'link in publication')
        if path.is_file():
            rec = path.stat()
            require(rec.st_ino not in inodes and rec.st_nlink==1,'reused artifact')
            inodes.add(rec.st_ino)
            actual[str(path.relative_to(folder))] = sha(checked_bytes(path))
    require(actual==files,'unaccounted or damaged publication')
    return inodes


def historical_pair(proof,version,output):
    require(proof.parent==output.parent==HERE and re.fullmatch('check[0-9]{2}[.]jsonl',proof.name)
            and re.fullmatch('[0-9]{2}',version) and re.fullmatch('pair[0-9]{2}[.]jsonl',output.name),'paths')
    verify_proof(proof)
    pin = sha(checked_bytes(proof))
    folders,refs,receipts = {},{},{}
    for role in ROLES:
        name = f'C131_{role}_{version}'
        grant = checked_bytes(COORD/(name+'.json'))
        decision(grant,role,version,pin)
        root = TEMP/name
        log = checked_bytes(root/'run.jsonl')
        receipt = list(map(parse_entry,log.splitlines()))
        require(receipt[0]['go']==sha(grant) and receipt[-1]['event']=='SUCCESS','missing role receipt')
        receipts[role] = sha(log)
        folders[role] = root/role
        refs[role] = DIAP/'data/run'/f'diap_c118_{role}_01'/'selected'
    # The independent-role reserve includes this short log. No old policies run here.
    require(room(TEMP)>=GIB+1024**2,'space for verification')
    started = time.monotonic()
    with output.open('xb') as f:
        emit = journal(f)
        emit('START',proof=pin,receipts=receipts,runner=sha(checked_bytes(Path(__file__))),
             calls=0,version=version)
        try:
            seen = set()
            for role in ROLES:
                root = folders[role].parent
                require(sha(checked_bytes(root/'run.jsonl'))==receipts[role],'receipt change')
                item = check_published(root,role,pin)
                inodes = check_tree(folders[role],item['files'])
                require(not seen.intersection(inodes),'cross-role link')
                seen.update(inodes)
                emit('VERIFIED',role=role,files=len(inodes),binding=item['binding'])
            compare_pair(folders,'R',refs,PINS,_descriptors(),emit)
            for role in ROLES:
                require(sha(checked_bytes(folders[role].parent/'run.jsonl'))==receipts[role],'receipt change')
            verify_proof(proof)
            emit('PASS',elapsed=time.monotonic()-started,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            emit('INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e))
            raise


if __name__=='__main__':
    historical_pair(Path(sys.argv[1]).absolute(),sys.argv[2],Path(sys.argv[3]).absolute())
