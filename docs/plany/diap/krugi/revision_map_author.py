"""Frozen R metadata only, no execution or archive imports."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from revision_map_author_rows import MASK,registry,log_entry,centres,gaps,require,unique,invalid

ROOT = Path(__file__).absolute().parents[4]
D = Path('docs/plany/diap')
INDEX = {'author':'72b5d8004e459c1d4070ae3f70cfb7eeafd3ef99618010ec68b6e792c40e8661',
         'check':'4828f50708cc6968e01dea1afea64b55ecf22e3385d559c5fe4ce11708ae77cc'}
CARD = '742aa07c86c1784ae7b82ea34860f94deaf7e3106f88f5bab1de2bf0ef5cb6f9'
REG = '855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea'
FIXED = ('c_reestr.py c_variant.py c_progon.py c_portfel.py pre100_R_review.md retro_R.md '
         'retro_centres.md c124_report.md c125_report.md c126_report.md c128_report.md').split()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def encode(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()


def read(root,path,expected=None):
    require(not path.is_absolute() and '..' not in path.parts,'PATH')
    fd = os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        for folder in path.parts[:-1]:
            old,fd = fd,os.open(folder,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
            os.close(old)
        with os.fdopen(os.open(path.name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd),'rb') as f:
            require(stat.S_ISREG(os.fstat(f.fileno()).st_mode),'TYPE')
            payload = f.read()
    finally:
        os.close(fd)
    if expected is not None:
        require(sha(payload)==expected,'SHA')
    return payload


def inventory(root):
    data = []
    for role,expected in INDEX.items():
        raw = read(root,D/f'state/revision_index_{role}_02/index.json',expected)
        data.append(json.loads(raw,object_pairs_hook=unique,parse_constant=invalid))
    require(encode(data[0])==encode(data[1]),'INDEX')
    return data[0]


def generate(root):
    index = inventory(root)
    card = read(root,D/'kartochki/REVISION_MAP.md',CARD)
    refs = {name:expected for expected,name in re.findall(
        r'^([a-f0-9]{64}) ([a-z0-9A-Z_]+\.(?:py|md))$',card.decode(),re.M)}
    require(set(refs)==set(FIXED),'CONTRACT')
    for name in FIXED:
        folder = Path('scripts/diap') if name.endswith('.py') else D/'krugi'
        raw = read(root,folder/name,refs[name])
        if name=='retro_centres.md':
            cent = centres(raw.decode())
    refs['reestr.csv'] = REG
    reg = registry(read(root,D/'cel/reestr.csv',REG),index['registry'])
    logs = {}
    for name,info in sorted(index['csv'].items()):
        require(re.fullmatch(MASK,name),'NAME')
        payload = None
        if info is not None:
            refs[name] = info[0]
            payload = read(root,D/'cel'/name,info[0])
        logs[name] = log_entry(name,index,payload)
    return dict(refs=refs,registry=reg,logs=logs,centres=cent,gaps=gaps(reg,logs,cent))


def syncdir(path):
    fd = os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(f,payload):
    f.write(payload)
    f.flush()
    os.fsync(f.fileno())


def run(root):
    state = root/D/'state'
    require(state.resolve(strict=True)==state,'PATH')
    out = state/'revision_map_author_01'
    out.mkdir(exist_ok=False)
    syncdir(state)
    with (out/'journal.jsonl').open('xb') as journal:
        def log(status,**info):
            when = datetime.now(timezone.utc).isoformat()
            write(journal,encode(dict(status=status,utc=when,**info))+b'\n')
            syncdir(out)
        log('START',card=CARD,indices=INDEX)
        code = {}
        try:
            code = {m:sha(read(root,D/'krugi'/m)) for m in ('revision_map_author.py','revision_map_author_rows.py')}
            result = encode(generate(root))
            for key,digest in code.items():
                read(root,D/'krugi'/key,digest)
            with (out/'map.json').open('xb') as stream:
                write(stream,result)
            syncdir(out)
            read(root,D/'state/revision_map_author_01/map.json',sha(result))
        except BaseException as e:
            log('ERROR',error=type(e).__name__,code=code)
            return False
        log('SUCCESS',sha256=sha(result),code=code)
        return True


if __name__=='__main__':
    import sys
    if sys.argv[1:]!=['--registered-author-01']:
        raise SystemExit('Explicit authorized invocation required')
    raise SystemExit(0 if run(ROOT) else 1)
