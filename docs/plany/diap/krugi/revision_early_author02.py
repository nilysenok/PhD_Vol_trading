"""Д-212. Extract two pinned legacy development summaries. No strategy imports."""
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


ROOT = Path(__file__).resolve().parents[4]
BASE = Path('docs/plany/diap')
DEST = BASE / 'state/revision_early_author_02'
CARD = BASE / 'kartochki/REVISION_EARLY.md'
CARD_SHA = 'f71c7ed105e34f13edc79919e3a11b088e7ea94dccb32c369fc3b0d549b71674'
CARD02 = BASE / 'kartochki/REVISION_EARLY_02.md'
CARD02_SHA = '93489a1d8028f7feae2cb4a41d41b21e6f938918ff5c0aec85a3aee8bf11c7ea'
BLOBS = {'B': '513515d3d4257bc3daf647643ee1b7bed2edb48a',
         'C': '0d095388b8f66ad93e4f3437771e8c1e0e193520'}
B = ('krug nomer strategiya hash sharpe_ew dohodnost_pct ekspoziciya_pct sdelok_vhodov_v_god '
     'prosadka_pct dolya_pribylnyh_dnej_pct vhodov_vsego pustoj klyuch_vhodov rezhim sharpe_obratnye_vol').split()
C = ('variant strategiya opisanie hash sharpe_ew_2018_2021 dohodnost_pct_2018_2021 ekspoziciya_pct_2018_2021 '
     'vhodov_vsego_2018_2021 sharpe_po_godam_2018_2021 sharpe_bez_luchshej_bumagi_2018_2021 luchshaya_bumaga').split()
VARIANTS = {f'R5-0{i}': 'S6' for i in range(7)}
VARIANTS.update({'R5-9': 'S5', 'R5-10': 'S6'})


class Invalid(Exception):
    """Fixed codes only."""


def need(ok, code):
    if not ok:
        raise Invalid(code)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(root, oid):
    need(re.fullmatch('[a-f0-9]{40}', oid), 'oid')
    command = ['git', '--no-replace-objects', '--no-lazy-fetch', 'cat-file', 'blob', oid]
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_NO_LAZY_FETCH='1', GIT_NO_REPLACE_OBJECTS='1', GIT_TERMINAL_PROMPT='0')
    proc = subprocess.run(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, shell=False)
    need(proc.returncode == 0, 'git')
    raw = proc.stdout
    header = f'blob {len(raw)}\0'.encode('ascii')
    need(hashlib.sha1(header + raw).hexdigest() == oid, 'blob_sha')
    return raw


def uint(s):
    need(re.fullmatch('[0-9]+', s), 'uint')
    return s.lstrip('0') or '0'


def number(s):
    need(re.fullmatch('[+-]?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?', s), 'number')
    need(Decimal(s).is_finite(), 'finite')


def records(raw, fields):
    source = io.StringIO(raw.decode('utf-8'), newline='')
    rows = csv.reader(source, strict=True)
    need(next(rows, None) == fields, 'header')
    for n, cells in enumerate(rows, start=2):
        if cells:
            need(len(cells) == len(fields), 'width')
            yield str(n), cells


def variants(raw):
    result, ids = {}, set()
    for pos, r in records(raw, B):
        need(r[13] == 'validaciya', 'mode')
        if r[2] not in ('S5', 'S6') or r[0] not in ('1', '2', '3', '4', '5', '6'):
            continue
        key = (r[0], uint(r[1]), r[2])
        need(key not in ids, 'duplicate')
        ids.add(key)
        need(re.fullmatch('[a-f0-9]{16}', r[3]), 'hash')
        for s in r[4:10]:
            number(s)
        need(r[11] == ('да' if uint(r[10]) == '0' else 'нет'), 'empty')
        result[pos] = dict(zip(B[:12], r[:12]))
    return result


def neighbours(raw):
    result, remaining = {}, VARIANTS.copy()
    for pos, r in records(raw, C):
        need(remaining.pop(r[0], None) == r[1], 'variant')
        need(re.fullmatch('[a-f0-9]{16}', r[3]), 'hash')
        for s in r[4:7]:
            number(s)
        entries = uint(r[7])
        annual = r[8].split(' / ')
        need(len(annual) == 4, 'years')
        for s in annual:
            number(s)
        if r[9] or entries != '0':
            number(r[9])
        row = {C[i]: r[i] for i in (0, 1, 3, 4, 5, 6, 7)}
        row[C[8]] = annual
        row[C[9]] = r[9] or None
        result[pos] = row
    need(not remaining, 'missing')
    return result


def pack(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()


def durable(stream, obj):
    stream.write(pack(obj))
    stream.flush()
    os.fsync(stream.fileno())


def log(stream, status, **fields):
    durable(stream, dict(status=status, utc=datetime.now(timezone.utc).isoformat(), **fields))


def execute(root):
    folder = root / DEST
    need(folder.resolve() == folder, 'destination')
    folder.mkdir()
    with (folder / 'journal.jsonl').open('xb') as journal:
        log(journal, 'START', sections=['B', 'C'])
        section = 'contract'
        try:
            path = root / CARD
            need(path.resolve() == path and sha(path.read_bytes()) == CARD_SHA, 'card')
            path02 = root / CARD02
            need(path02.resolve() == path02 and sha(path02.read_bytes()) == CARD02_SHA, 'card02')
            code = sha(Path(__file__).read_bytes())
            inputs, result = {}, {}
            for section, parse in [('B', variants), ('C', neighbours)]:
                raw = blob(root, BLOBS[section])
                inputs[section] = sha(raw)
                result[section] = parse(raw)
            section = 'publish'
            payload = pack(result)
            with (folder / 'early.json').open('xb') as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            log(journal, 'SUCCESS', sha256=sha(payload), inputs=inputs, code=code, card=CARD_SHA, card02=CARD02_SHA)
            return True
        except BaseException as exc:
            log(journal, 'ERROR', section=section, reason=str(exc) if isinstance(exc, Invalid) else 'read_or_write')
            return False


def main():
    if sys.argv[1:] != ['--author']:
        return 2
    try:
        return 0 if execute(ROOT) else 1
    except BaseException:
        return 1


if __name__ == '__main__':
    sys.exit(main())
