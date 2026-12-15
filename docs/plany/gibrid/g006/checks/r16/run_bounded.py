"""Resume the identical frozen forecasts after documented numerical stop."""
import gzip
from pathlib import Path
import shutil
import subprocess
import sys
from storage import HERE
from reporting import assess, compare_old


def calculate():
    out=HERE/'own_bounded'
    out.mkdir()
    for name in ('predictions.jsonl.gz','frozen.jsonl.gz','prefix_checks.jsonl.gz','LOCK.json'):
        shutil.copyfile(HERE/'own'/name,out/name)
    print('IDENTICAL_FROZEN_BYTES_COPIED',flush=True)
    losses,refs=assess(out)
    print('OWN_RESULTS_FROZEN',flush=True)
    compare_old(out,losses,refs)
    print('OWN_R16_COMPLETE',flush=True)


def launch():
    with (HERE/'RUN_BOUNDED.txt.gz').open('xb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as log:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--calculate'],
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in iter(proc.stdout.readline,b''):
                log.write(line)
                log.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
            code=proc.wait()
            log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)


if __name__=='__main__':
    if sys.argv[1:]==['--calculate']:
        calculate()
    elif sys.argv[1:]==['--approved-same-frozen-r16']:
        launch()
    else:
        raise SystemExit('explicit authorized same-forecast continuation required')
