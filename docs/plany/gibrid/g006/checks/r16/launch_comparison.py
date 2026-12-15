"""Lossless comparison logs; callers must have the registered stage admission."""
import argparse
import gzip
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('stage',choices=('primary','corrected'))
parser.add_argument('--suffix',default='INITIAL')
a=parser.parse_args()
if not a.suffix.replace('_','').isalnum():
    parser.error('simple log suffix required')
cmd=[sys.executable,'-u',str(here/('compare.py' if a.stage=='primary' else 'compare_corrected.py'))]
if a.stage=='primary':
    cmd.append('--approved-author-comparison')
logpath=here/f'COMPARE_{a.stage.upper()}_{a.suffix}.txt.gz'
with logpath.open('xb') as raw:
    with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        for line in iter(proc.stdout.readline,b''):
            log.write(line)
            log.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        code=proc.wait()
        log.write(('EXIT_CODE '+str(code)+'\n').encode())
raise SystemExit(code)
