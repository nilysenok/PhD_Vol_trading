"""One independent pass through 72 EIA static slots. No economic data exports."""
import csv
import subprocess
import sys
import time
from fetch import HERE,SLOTS,SOURCES,retrieve
from inspect_pdf import inspect_bytes

CARD=SOURCES/'s08/CARD.md'
ROOT=HERE.parents[5]


def guard():
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError('workspace')
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).strip()!=b'gl3-v-gibrid':
        raise ValueError('branch')
    if subprocess.check_output(['git','show','a9e33b494:'+str(CARD.relative_to(ROOT))],cwd=ROOT)!=CARD.read_bytes():
        raise ValueError('card changed')


def main():
    guard()
    if sys.argv[1:]!=['--approved-serial']:
        raise SystemExit('explicit serial permit required')
    subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','test_s08.py'],cwd=HERE,check=True)
    with (HERE/'slots.csv').open('x') as out,(HERE/'events.csv').open('x') as ev,(HERE/'http.csv').open('x') as http:
        slots=csv.DictWriter(out,fieldnames='slot status name sha size sample created modified reversed pages missing_pages method error'.split())
        hits=csv.DictWriter(ev,fieldnames='slot page kind seq local around event dates'.split())
        requests=csv.DictWriter(http,fieldnames='slot url attempt utc status'.split())
        for writer in (slots,hits,requests):
            writer.writeheader()
        stopped=False
        for key in SLOTS:
            if stopped:
                slots.writerow(dict(slot=key,status='not_checked'))
                continue
            doc,buf,stopped=retrieve(key,requests.writerow)
            http.flush()
            if buf:
                info,metadata=inspect_bytes(buf,key)
                del buf
                doc.update(info)
                for hit in metadata:
                    hits.writerow(dict(slot=key,**hit))
            slots.writerow(dict(slot=key,**doc))
            out.flush()
            ev.flush()
            print(key,doc['status'],doc.get('sample',''),flush=True)
            if not stopped:
                time.sleep(.25)


if __name__=='__main__':
    main()
