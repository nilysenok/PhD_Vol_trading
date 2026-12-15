"""Closed allowlist; importing this module never opens a file."""
import csv
import gzip
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from datetime import date
from model import KEY, METHODS, MENUS, issue, validate_fallback

ROOT = Path(__file__).resolve().parents[6]
SOURCE = Path(__file__).resolve().parent.parent / 'r15a' / 'out'
EXPECTED = {
 'forecasts': '46cc20b219a9f353f1b7d3e288310f824a4f93a259b4b618ec62733960d3c3b9',
 'mu': 'f39c9c329818507e317f6c68d1934bdcd763f38342e2232bee477adf6c740bcb',
 'codes': 'd6fe4de71847e08434bc007d9aaa42c5deee792dd6d0350785432ba7cc74289e',
 'labels': '797695d4b31f0b47522c2ec61d95509fdf50d278b62076aa341942e46f249c70',
 'by_block': 'dcc0c574ca6d8ec1b2544f0882e8f0e9ce0b965aff8eda97aa803893dab209e9',
 'frozen': 'df8a6ecd07b2b71ab29286531515f71c2751910aaa826d0ce469138effc3d489',
 'manifest': 'bcf7449a5910ad9f3a7db93167c6e311c3d887aa13ec6b08d79edc92a5459300'}
CARD_SHA = 'aa2bb01865672a5cbd6f5210cd70d8f95d4082ab46a4ec2260897b7fce74e236'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def path_for(name):
    if name not in EXPECTED:
        raise ValueError('outside source allowlist')
    path = SOURCE / (name + '.csv.gz')
    for p in (path, *path.parents):
        if p.is_symlink():
            raise ValueError('symlink not allowed')
    return path


def verify_inputs():
    for name, sha in EXPECTED.items():
        if digest(path_for(name)) != sha:
            raise ValueError('source SHA mismatch: ' + name)


def read(name, required):
    with gzip.open(path_for(name), 'rt', newline='') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        if not cols or len(cols) != len(set(cols)) or not set(required) <= set(cols):
            raise ValueError('invalid source schema: ' + name)
        rows = list(reader)
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('malformed CSV')
    return rows, cols


def key(r):
    return tuple(r[k] for k in KEY)


def keys(rows):
    ks = [key(r) for r in rows]
    if len(ks) != len(set(ks)):
        raise ValueError('duplicate key')
    for r in rows:
        if r['branch'] not in ('E2016', 'E2018') or r['h'] != '22':
            raise ValueError('unexpected branch/horizon')
        s = date.fromisoformat(r['date'])
        end = int(r['branch'][1:])
        if not (2015 <= s.year <= end) or not r['ticker']:
            raise ValueError('date outside sealed early branch')
        block = str(end) if s.year == end else f'{s.year}Q{(s.month-1)//3+1}'
        if r['block'] != block:
            raise ValueError('query date outside specified block')
    return ks


def write(path, rows):
    if path.exists():
        raise FileExistsError(path)
    if not rows:
        raise ValueError('output schema must not be inferred from empty list')
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
            import io
            with io.TextIOWrapper(zipped, newline='') as text:
                writer = csv.DictWriter(text, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)


def issue_inputs(forecasts, mus, codes):
    if keys(forecasts) != keys(mus) or keys(mus) != keys(codes):
        raise ValueError('input key order differs')
    output, masks = [], []
    for f, m, c in zip(forecasts, mus, codes):
        e = tuple(float(f['E' + str(j)]) for j in (5, 22, 63))
        mu = {method: float(m[method]) for method in METHODS}
        active = validate_fallback(e, mu, c)
        decisions = issue(e, mu, active)
        for method in METHODS:
            oldcode, oldf = decisions['M0', method]
            # CSV numeric code may be 5/22/63; exact code text otherwise.
            if str(c[method]) != oldcode or float(f[method]) != oldf:
                raise ValueError('M0 code/level mismatch')
        row = {k: f[k] for k in KEY}
        row.update(zip(('E5', 'E22', 'E63'), e))
        row.update({'mu_' + method: mu[method] for method in METHODS})
        mask = {k: c[k] for k in (*KEY, 'active', 'reason', 'g')}
        mask.update({'active' + method: c['active' + method] for method in METHODS})
        for (menu, method), (code, level) in decisions.items():
            field = 'R16_' + menu + '_' + method
            if menu != 'M0':
                row[field] = level
                mask['code_' + field] = code
            row['M0_' + method] = float(f[method])
        output.append(row)
        masks.append(mask)
    return output, masks


def freeze(output, masks, out):
    groups = {}
    for row in output:
        groups.setdefault((row['branch'], row['block']), []).append(row)
    records = []
    schema = list(output[0])
    schema_sha = hashlib.sha256(json.dumps(schema, separators=(',', ':')).encode()).hexdigest()
    for (branch, block), rows in groups.items():
        for menu in MENUS:
            for method in METHODS:
                field = 'R16_' + menu + '_' + method
                h = hashlib.sha256()
                for r in rows:
                    h.update(struct.pack('<d', r[field]))
                records.append(dict(branch=branch, block=block, h=22, menu=menu,
                                    method=method, rows=len(rows), sha256=h.hexdigest(),
                                    schema_sha256=schema_sha,
                                    index_sha256=hashlib.sha256(''.join(
                                        json.dumps([str(r[k]) for k in KEY],
                                                   separators=(',', ':'))+'\n'
                                        for r in rows).encode()).hexdigest()))
    write(out / 'forecasts.csv.gz', output)
    write(out / 'codes.csv.gz', masks)
    write(out / 'frozen.csv.gz', records)
    return records
