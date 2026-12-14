"""Strict, isolated projection of the two allowed legacy publications."""
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1]
CARD = 'f71c7ed105e34f13edc79919e3a11b088e7ea94dccb32c369fc3b0d549b71674'
CARD02 = '93489a1d8028f7feae2cb4a41d41b21e6f938918ff5c0aec85a3aee8bf11c7ea'
IDS = {'B':'513515d3d4257bc3daf647643ee1b7bed2edb48a','C':'0d095388b8f66ad93e4f3437771e8c1e0e193520'}
B = ('krug nomer strategiya hash sharpe_ew dohodnost_pct ekspoziciya_pct '
     'sdelok_vhodov_v_god prosadka_pct dolya_pribylnyh_dnej_pct vhodov_vsego '
     'pustoj klyuch_vhodov rezhim sharpe_obratnye_vol').split()
C = ('variant strategiya opisanie hash sharpe_ew_2018_2021 dohodnost_pct_2018_2021 '
     'ekspoziciya_pct_2018_2021 vhodov_vsego_2018_2021 sharpe_po_godam_2018_2021 '
     'sharpe_bez_luchshej_bumagi_2018_2021 luchshaya_bumaga').split()
NEEDED = {f'R5-{i:02}':'S6' for i in range(7)}
NEEDED.update({'R5-9':'S5','R5-10':'S6'})
REAL = re.compile(r'[+-]?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?')


class Invalid(Exception):
    pass


def require(ok,code):
    if not ok:
        raise Invalid(code)


def number(s):
    require(REAL.fullmatch(s) and Decimal(s).is_finite(),'NUM')
    return s


def integer(s):
    require(re.fullmatch('[0-9]+',s),'INT')
    return s.lstrip('0') or '0'


def identity(s):
    require(re.fullmatch('[0-9a-f]{16}',s),'HASH')


def project_b(v,seen):
    require(v[13]=='validaciya','MODE')
    if v[2] not in ('S5','S6') or v[0] not in {'1','2','3','4','5','6'}:
        return None
    key = v[0],integer(v[1]),v[2]
    require(key not in seen,'DUP')
    seen.add(key)
    identity(v[3])
    for i in range(4,10):
        number(v[i])
    require(v[11]==('да' if integer(v[10])=='0' else 'нет'),'EMPTY')
    return {B[i]:v[i] for i in range(12)}


def project_c(v,seen):
    require(NEEDED.get(v[0])==v[1],'VARIANT')
    require(v[0] not in seen,'DUP')
    seen.add(v[0])
    identity(v[3])
    record = {C[i]:v[i] for i in (0,1,3,7)}
    for i in range(4,7):
        record[C[i]] = number(v[i])
    count = integer(v[7])
    years = v[8].split(' / ')
    require(len(years)==4,'YEARS')
    record[C[8]] = [number(x) for x in years]
    record[C[9]] = None if not v[9] and count=='0' else number(v[9])
    return record


def parse(section,buf):
    require(section in IDS,'SECTION')
    header,fn = (B,project_b) if section=='B' else (C,project_c)
    reader = csv.reader(io.StringIO(buf.decode('utf-8'),newline=''),strict=True)
    require(next(reader,None)==header,'HEADER')
    kept,seen = {},set()
    for i,v in enumerate(reader,2):
        if not v:
            continue
        require(len(v)==len(header),'WIDTH')
        item = fn(v,seen)
        if item is not None:
            kept[str(i)] = item
    require(section=='B' or seen==set(NEEDED),'COVERAGE')
    return kept


def load(section):
    env = dict(PATH=os.environ['PATH'],GIT_NO_REPLACE_OBJECTS='1',GIT_NO_LAZY_FETCH='1',
               GIT_TERMINAL_PROMPT='0',GIT_ALLOW_PROTOCOL='',GIT_CONFIG_NOSYSTEM='1',
               GIT_CONFIG_GLOBAL=os.devnull)
    proc = subprocess.run(['git','cat-file','blob',IDS[section]],cwd=BASE.parents[2],
                          env=env,stdin=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                          stdout=subprocess.PIPE,check=False,shell=False)
    require(proc.returncode==0,'GIT')
    return proc.stdout


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()


def sync(f,b):
    require(f.write(b)==len(b),'WRITE')
    f.flush()
    os.fsync(f.fileno())


def run():
    out = BASE/'state/revision_early_check_02'
    require(out.parent.resolve()==out.parent,'OUTPUT')
    out.mkdir(exist_ok=False)
    with (out/'journal.jsonl').open('xb') as journal:
        def log(status,**kw):
            sync(journal,encode(dict(status=status,utc=datetime.now(timezone.utc).isoformat(),**kw)))
        log('START',sections=['B','C'])
        section = 'META'
        try:
            code = sha(Path(__file__).read_bytes())
            card = sha((BASE/'kartochki/REVISION_EARLY.md').read_bytes())
            require(card==CARD,'CARD')
            card02 = sha((BASE/'kartochki/REVISION_EARLY_02.md').read_bytes())
            require(card02==CARD02,'CARD02')
            results,inputs = {},{}
            for section in ('B','C'):
                buf = load(section)
                prefix = b'blob '+str(len(buf)).encode('ascii')+b'\0'
                require(hashlib.sha1(prefix+buf).hexdigest()==IDS[section],'BLOB')
                inputs[section] = sha(buf)
                results[section] = parse(section,buf)
            section = 'OUT'
            payload = encode(results)
            with (out/'early.json').open('xb') as f:
                sync(f,payload)
            log('SUCCESS',code=code,card=card,card02=card02,sha256=sha(payload),inputs=inputs)
            return 0
        except BaseException as exc:
            reason = exc.args[0] if type(exc) is Invalid else 'FAULT'
            log('ERROR',reason=reason,section=section)
            return 1


if __name__=='__main__':
    try:
        exitcode = run()
    except BaseException:
        exitcode = 1
    sys.exit(exitcode)
