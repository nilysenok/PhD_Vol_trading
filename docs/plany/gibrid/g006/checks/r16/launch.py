"""Lossless compressed primary log. Explicitly authorized historical stage only."""
import gzip
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
path=here/'RUN_INITIAL.txt.gz'
with path.open('xb') as raw:
    with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as log:
        proc=subprocess.Popen([sys.executable,'-u',str(here/'run.py'),'--approved-history-r16'],
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        for line in iter(proc.stdout.readline,b''):
            log.write(line)
            log.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        code=proc.wait()
        log.write(('EXIT_CODE '+str(code)+'\n').encode())
raise SystemExit(code)
