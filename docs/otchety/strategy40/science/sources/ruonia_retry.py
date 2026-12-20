"""Second receipt. Same range and query, validate fractional seconds exactly."""
import re
from datetime import datetime
import ruonia_range as first
from ruonia_range import (ROOT,HERE,MAX,CUTOFF,query,parts,need,write,digest,NoRedirect,build_opener,
                          SHAPE,spec,json,coverage,parse,LAST)
PREVIOUS='c89f6a812b65521d880c6856d98d9a94aebc89508fe376416bbf620e59ee09f0'


def publication(raw,day):
    if not raw:
        return None
    match=re.fullmatch(r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,7}))?(Z|[+-]\d\d:\d\d)?',raw)
    need(match,'ISO publication format')
    seconds,frac,zone=match.groups()
    zone=(zone or '').replace('Z','+00:00')
    # Only calendar date and time-of-day counts are used. Keep the 7th digit when present.
    parsed=datetime.fromisoformat(seconds+zone)
    need(day<=parsed.date()<=LAST,'publication day')
    class Stamp:
        def date(self):
            return parsed.date()
        def timetz(self):
            return self
        def isoformat(self):
            return seconds[11:]+('.'+frac if frac else '')+zone
    return Stamp()


def run():
    base=ROOT/'ruonia_02'
    need(not base.exists() and base.resolve()==base,'path')
    files=('ruonia_retry.py','test_ruonia_retry.py','RUONIA_RETRY.md','ruonia_range.py','test_ruonia_range.py','RUONIA_RANGE.md','ruonia_shape.py',
           'test_ruonia_shape.py','RUONIA.md','cbr_fx.py','bank_shape.py')
    code={n:digest((HERE/n).read_bytes()) for n in files}
    with (HERE/'ruonia_02.jsonl').open('x') as out:
        write(out,'START',code=code,previous=PREVIOUS,shape=SHAPE,service=spec.SERVICE,action=spec.ACTION)
        try:
            proof=(HERE/'ruonia_shape_01.jsonl').read_bytes()
            need(digest(proof)==SHAPE and json.loads(proof.splitlines()[-1])['event']=='PASS','shape')
            previous=(HERE/'ruonia_01.jsonl').read_bytes()
            need(digest(previous)==PREVIOUS,'earlier receipt')
            old=list(map(json.loads,previous.splitlines()))
            need([e['event'] for e in old]==['START','REQUEST','BYTES','STOP']
                 and old[0]['code'].items()<=code.items(),'previous scope')
            first.publication=publication
            base.mkdir()
            annual=[]
            for name,a,b in parts():
                b=min(b,CUTOFF)
                req=query(a,b)
                write(out,'REQUEST',first=str(a),last=str(b),sha=digest(req.data))
                with build_opener(NoRedirect).open(req,timeout=30) as f:
                    need(f.status==200 and f.geturl()==spec.SERVICE,'endpoint')
                    raw=f.read(MAX+1)
                write(out,'BYTES',sha=digest(raw),size=len(raw))
                if name=='all':
                    need(digest(raw)==old[2]['sha'] and digest(req.data)==old[1]['sha'],'source changed')
                rows=parse(raw,a,b)
                with (base/(name+'.xml')).open('xb') as data:
                    data.write(raw)
                write(out,'CHECKED',file=name,n=len(rows))
                if name=='all':
                    all_rows=rows
                else:
                    annual.extend(rows)
            result=coverage(all_rows,annual)
            write(out,'PASS',**result)
            print({k:v if k!='times' else len(v) for k,v in result.items()})
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,status=getattr(e,'code',None),reason=str(e)[:100])
            raise


if __name__=='__main__':
    run()
