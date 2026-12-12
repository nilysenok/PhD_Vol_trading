"""Read-only call trap; does not replace or monkeypatch production functions."""
from pathlib import Path
import sys

FORBIDDEN={
    'c105_inputs.py':{'load_markets'},'c_dannye.py':{'chitat_bary'},
    'c_dvizhok.py':{'poschitat'},
    'c109_training.py':{'fit_cutoff','train_schedule'},
    'c109_independent_training.py':{'fit_cutoff','train_schedule'},
    'c109_models.py':{'fit_integer'},'c109_independent_fit.py':{'fit_integer','fit_histogram'},
    'c109_ridge.py':{'fit_ridge'},'c109_independent_ridge.py':{'fit_ridge'},
    'c109_execution.py':{'execute','single_ticker'},
    'c109_independent_execution.py':{'execute'},
    'c109_pipeline.py':{'central_result'},'c109_independent_pipeline.py':{'central_result'},
}


class CallTrap:
    def __init__(self,mirror):
        self.calls=[];self.files={}
        for path in Path(mirror).rglob('*.py'):
            if path.name in FORBIDDEN:self.files[str(path)]=FORBIDDEN[path.name]

    def profile(self,frame,event,arg):
        if event=='call' and frame.f_code.co_name in self.files.get(frame.f_code.co_filename,()):
            self.calls.append(frame.f_code.co_filename+':'+frame.f_code.co_name)
            raise RuntimeError('Forbidden fit/execute/ETL/external-market call in saved postcheck')

    def install(self):sys.setprofile(self.profile)

    def close(self):sys.setprofile(None)
