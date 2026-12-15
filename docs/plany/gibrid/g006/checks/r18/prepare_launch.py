"""Preserve first SOURCE/PREPARE stdout/stderr without ever invoking evaluate."""
from pathlib import Path
import gzip,subprocess,sys
HERE=Path(__file__).resolve().parent

if __name__=='__main__':
    with (HERE/'PREPARE_INITIAL.txt.gz').open('xb')as handle:
        with gzip.GzipFile(filename='',fileobj=handle,mode='wb',mtime=0)as log:
            child=subprocess.Popen([sys.executable,'-B','-W','error::RuntimeWarning','-u',str(HERE/'prepare18.py')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in iter(child.stdout.readline,b''):
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            code=child.wait();log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)
