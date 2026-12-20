"""Assemble the same signed tables in one process, reuse only read-only signed arrays."""
import contextlib
import csv
import io
import json
import sys
from unittest.mock import patch
from flow6 import HERE
import tables6
import cycles6
import ticket6
import path6

ROLES = ('DG','EI','FJ')


def capture(function,*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args)
    return out.getvalue()


def cached(n,read):
    fields = ['state','trades','rights','ranking','gross','fee','night','intra','payout',
              'diagnostic_close','diagnostic_next']
    fields.extend(tag+'_'+k for tag in ('main','entry','exit','both') for k in
             ('orders','fills','held','rights','reasons','events','rolled','denied',
              'expired','P','G','C'))
    source = read(n,HERE,fields)
    for book in source.values():
        for v in book.values():
            v.setflags(write=False)
    def select(number,folder,keys):
        if folder!=HERE or number!=n or not keys:
            return read(number,folder,keys)
        assert not set(keys)-set(fields),set(keys)-set(fields)
        return {key:{k:entry[k] for k in keys if k in entry} for key,entry in source.items()}
    return select


def tables(n,cache=True):
    jobs = [('read','G,I,J'),('split','G,I,J'),('liveproof',),('pair',','.join(ROLES)),
            ('capital',),('size',','.join(ROLES))]
    parts = {}
    with contextlib.ExitStack() as stack:
        if cache:
            stack.enter_context(patch.object(tables6,'signed',cached(n,tables6.signed)))
        for job in jobs:
            parts[job[0]] = capture(tables6.run,job[0],n,*job[1:])
        for tag,fn in [('path',path6.show),('ticket',ticket6.audit),('cycles',cycles6.show)]:
            parts[tag] = capture(fn,n)
    return parts


def report(n,write):
    path = HERE/f'REPORT{n}.md'
    original = path.read_text()
    raw = json.loads((HERE/f'out{n}.json').read_text())
    extra = tables(n)
    body = ''.join('\n'+value for value in extra.values())
    if write:
        assert '## Разбор тройки' not in original and body[:200] not in original
        with path.open('a') as f:
            f.write(body)
    assert body in path.read_text()
    for i,line in enumerate(original.splitlines(),1):
        if i in (10,11,12,16,17,18,22,23,24,37,38,39):
            print(line.strip().replace(' | ',' '))
    for k,r in raw['candidates'].items():
        c = r['controls']['K0']
        edges = []
        for field in ('omit_year_pp','omit_ticker_pp'):
            pairs = sorted((round(c['trading_delta_pp']['main']['full']-z,3),j)
                           for j,z in c[field].items())
            edges.extend([pairs[0],pairs[-1]])
        print(k,r['insufficient'],r['fail'],len(r['u6']['blocked']),
            r['bootstrap']['nonpositive'],*edges)
    for tag in ('liveproof','split','capital','size','pair','path','cycles'):
        for row in extra[tag].splitlines():
            if not row.startswith('| '):
                continue
            fields = [v.strip() for v in row.split('|')[1:-1]]
            if fields[0] not in ('A','B','C'):
                continue
            if tag=='split' and fields[1]!='H':
                continue
            if tag=='cycles' and fields[1]!='main':
                continue
            if tag=='size' and (fields[1] not in ('D','E','F','G','I','J','K1') or len(fields)!=5):
                continue
            if tag=='pair' and int(fields[3])>=12 and int(fields[4])>=3:
                continue
            print(' '.join(fields))


if __name__=='__main__':
    report(int(sys.argv[1]),'--write' in sys.argv)
