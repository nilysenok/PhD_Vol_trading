"""One fixed post-prepare check per immutable compressed log."""
from pathlib import Path
import gzip,subprocess,sys
HERE=Path(__file__).resolve().parent
ALLOWED=('check_anchors18','replay18','trace18','supplement18')

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1]not in ALLOWED:raise SystemExit('fixed check name required')
    name=sys.argv[1]
    with(HERE/(name+'_INITIAL.txt.gz')).open('xb')as handle:
        with gzip.GzipFile(filename='',fileobj=handle,mode='wb',mtime=0)as log:
            child=subprocess.Popen([sys.executable,'-B','-W','error::RuntimeWarning','-u',str(HERE/(name+'.py'))],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in iter(child.stdout.readline,b''):
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            code=child.wait();log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)
