"""Preserve every independent R18 comparison's initial stdout/stderr."""
from pathlib import Path
import gzip,subprocess,sys,os
HERE=Path(__file__).resolve().parent
ALLOWED=('compare_forecasts18','compare_ledger18','compare_apps18','compare_text18')

if __name__=='__main__':
    if len(sys.argv)not in (2,3)or sys.argv[1]not in ALLOWED:raise SystemExit('fixed check only')
    name=sys.argv[1];label=sys.argv[2]if len(sys.argv)==3 else'INITIAL'
    if label not in ('INITIAL','REPLAY1','REPLAY2'):raise SystemExit('fixed log label only')
    with(HERE/(name+'_'+label+'.txt.gz')).open('xb')as handle:
        with gzip.GzipFile(filename='',fileobj=handle,mode='wb',mtime=0)as log:
            env=dict(os.environ,R18_COMPARE_LABEL='INITIAL'if label=='INITIAL'else'R'+label[-1])
            child=subprocess.Popen([sys.executable,'-B','-W','error::RuntimeWarning','-u',str(HERE/(name+'.py'))],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
            for line in iter(child.stdout.readline,b''):
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            code=child.wait();log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)
