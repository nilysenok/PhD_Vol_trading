"""Identify the shape of the previously requested 2015–2021 XML. No values emitted."""
from collections import Counter
import re
import os
from datetime import datetime, timezone
import json
from pathlib import Path
import cbr_metals as m

PREVIOUS = '889bcec096c3350256c2ab64604183664838fb4ee0d0e59a20ad302485112d42'


def check():
    url = m.metal_url(m.FIRST,m.LAST)
    with (m.HERE/'metal_header_02.jsonl').open('x') as out:
        def log(event, **fields):
            print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,
                                  calls=0,return_tests=0,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',prior=PREVIOUS,url=url,code=m.sha(Path(__file__).read_bytes()))
        try:
            src = (m.HERE/'metals_02.jsonl').read_bytes()
            m.need(m.sha(src)==PREVIOUS,'receipt')
            rows = [json.loads(x) for x in src.splitlines()]
            m.need(rows[-1]['event']=='STOP' and rows[-3]['url']==url,'history')
            raw = m.get(url, {url})
            m.need(m.sha(raw)==rows[-2]['sha'],'source changed')
            root = m.parse(raw)
            m.need(root.tag == 'Metall' and len(root)>0, 'header')
            shape = lambda s: re.sub(r'[0-9]+','D',s or '')
            dates = Counter(shape(rec.get('Date')) for rec in root)
            numbers = Counter(shape(node.text) for rec in root for node in rec)
            pairs = sum(rec.findtext('Buy') == rec.findtext('Sell') for rec in root)
            log('PASS',sha=m.sha(raw),root=root.tag,keys=root.attrib,dates=dates,numbers=numbers,pairs=pairs,
                record=root[0].tag,attributes=sorted(root[0].attrib),fields=[x.tag for x in root[0]])
        except BaseException as e:
            log('STOP',error=type(e).__name__)
            raise


if __name__ == '__main__':
    check()
