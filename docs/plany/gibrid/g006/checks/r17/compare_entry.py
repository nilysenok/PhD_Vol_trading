"""Frozen independent results first; each comparison gets a new immutable log."""
from pathlib import Path
import gzip,sys,subprocess
from source import HERE


def run():
    if not(HERE/'own_eval_balanced/SCORED.jsonl.gz').exists()or not(HERE/'RMSE_FIX.jsonl.gz').exists():
        raise PermissionError('all own results and RMSE correction must be frozen')
    from compare_util import issues
    from compare_forecasts import forecasts,coefficients
    from storage import write
    result=forecasts();result['coefficients']=coefficients()
    result['issues']=len(issues)
    write(HERE/'FORECAST_COEFFICIENT_ISSUES_INITIAL.jsonl.gz',issues)
    write(HERE/'FORECAST_COEFFICIENT_RESULT_INITIAL.jsonl.gz',[result])
    print(result,flush=True)
    if issues:raise AssertionError('forecast/coefficient differences: '+str(len(issues)))


def launch():
    with(HERE/'COMPARE_FORECAST_INITIAL.txt.gz').open('xb')as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0)as log:
            proc=subprocess.Popen([sys.executable,'-B','-W','error::RuntimeWarning','-u',str(Path(__file__)),'--child'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in iter(proc.stdout.readline,b''):
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            code=proc.wait();log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)

if __name__=='__main__':run()if'--child'in sys.argv else launch()
