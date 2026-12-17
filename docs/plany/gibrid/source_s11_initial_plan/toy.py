"""Invented HTML only: strict annual-plan grammar and bounded caller mocks."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import ExitStack,redirect_stdout
import argparse
import io
import json
from . import parser as P,guard as G,collector as C,transport as T


def html(record):
    year=record['plan_year'];published=date.fromisoformat(record['stated_publication_date'])
    stamp=f'{P.MONTHS[published.month-1]} {published.day:02}, {published.year}'
    pairs=[(date(year,m,8),date(year,m,9)) for m in (1,3,4,6,7,9,11,12)]
    pairs.append((date(year+1,1,31),date(year+1,2,1)))
    rows=[]
    for number,(a,b) in enumerate(pairs):
        end=(P.MONTHS[b.month-1]+' ' if b.month!=a.month else '')+str(b.day)
        suffix=f', {a.year}' if number==8 else ''
        rows.append(f'{P.MONTHS[a.month-1]} {a.day}-{end}{suffix} ({P.WEEK[a.weekday()]}-{P.WEEK[b.weekday()]})')
    return ('<html><script>January 1, 2099</script><nav>Press Releases</nav><h2>Press Release</h2><p>'+stamp+
        '</p><h3>FOMC announces tentative meeting schedule for '+str(year)+'</h3><p>For immediate release</p>'+
        '<p>The FOMC announced its tentative meeting schedule for '+str(year)+':<br>'+ '<br>'.join(rows)+
        '</p><p>The quarterly conference plan is tentative.</p><p>For media inquiries, public contact</p>'+
        '<p>Last Update: '+stamp+'</p></html>').encode()


def check():
    records=G.universe()['documents']
    for record in records:
        body=html(record);out=P.parse(body,record)
        assert len(out['intervals'])==9 and out['intervals'][-1]['end']==f"{record['plan_year']+1}-02-01"
        assert out['publication_precision']=='DATE_ONLY' and out['actual_first_delivery'] is None
        assert out['eligible_origin_year']==record['plan_year'] and not out['latest_actual_schedule']
        assert '2099' not in out['source_text'] and all(r['future_statement_time'] is None for r in out['intervals'])
        for broken in (body.replace(b'Last Update:',b'Last Changed:'),body.replace(b'January 8-9',b'January 8-10'),
                       body.replace(b'For immediate release',b'For release someday'),body+body):
            try:P.parse(broken,record)
            except ValueError:pass
            else:raise AssertionError('invalid grammar accepted')
    def deny(_):raise ValueError('STOP_S11_PURE_DENY')
    with TemporaryDirectory() as folder,patch.object(C,'OUT',Path(folder)/'none'),patch.object(G,'authorize',deny):
        try:C.run()
        except ValueError:pass
        else:raise AssertionError('missing gate')
        assert not C.OUT.exists()
    permit=dict(scope=G.SCOPE,documents=records,auth_sha256='PURE')
    def fetch(url,limit):
        assert limit==1000000
        record=next(r for r in records if r['url']==url)
        return 200,'text/html',b'HTTP/1.1 200 OK\r\n\r\n',html(record),True
    with TemporaryDirectory() as folder,ExitStack() as stack,redirect_stdout(io.StringIO()):
        out,raw=Path(folder)/'work',Path(folder)/'raw'
        stack.enter_context(patch.object(C,'OUT',out));stack.enter_context(patch.object(C,'RAW',raw))
        stack.enter_context(patch.object(G,'authorize',lambda _:permit));stack.enter_context(patch.object(T,'fetch',fetch))
        C.run();manifest=json.loads((out/'manifest.json').read_text())
        assert manifest['GET_attempts']==6 and len(manifest['records'])==6 and not manifest['source_admitted']
        assert len(list(raw.iterdir()))==12
        try:C.run()
        except ValueError:pass
        else:raise AssertionError('attempt overwritten')
    print('PASS S11 invented6HTML/54intervals/header/unknownclock/9rows/crossmonth/guard/full6mock/nooverwrite; HTTP 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args();check()
