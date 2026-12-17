"""Pure interrupted-score attempt preservation on a temporary invented pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import numpy as np
from models_v2.gl3v.gibrid import a1_evaluate840 as E,a1_quality_io840 as I,a1_quality_math840 as M,screen591 as S,pair591 as P
class ScoreStop(RuntimeError):pass

def check():
    with TemporaryDirectory() as temp:
        parent=Path(temp)/'deep_840_A1';parent.mkdir();marker=parent/'pure.py';marker.write_text('immutable pure helper\n')
        out=parent/'data';key='full_2016_1'
        axis=np.array(['2016-01-05'],dtype='datetime64[D]');y=np.ones((1,17));names=np.array([str(i) for i in range(17)])
        forecasts={r:y.copy() for r in M.RULES}
        def score(*args,**kwargs):
            assert (out/'RUN_INTENT.json').is_file()
            lines=(out/'EXPOSURE.jsonl').read_text().splitlines();assert len(lines)==1
            row=json.loads(lines[0]);assert row['key']==key and row['ledger_rows']==20 and len(row['forecasts_sha256'])==20
            raise ScoreStop('invented first score failure')
        with patch.object(E,'OUT',out),patch.object(E,'preflight',return_value=({}, {key:{'actual_support':True}}, {key:{}}, {})),patch.object(I,'load',return_value=(names,axis,y,forecasts)),patch.object(S,'source',return_value=object()),patch.object(P,'query',return_value={'t':np.zeros_like(y,int)}),patch.object(M,'score',score):
            try:E.run()
            except ScoreStop:pass
            else:raise AssertionError('missing interrupted score')
            assert marker.read_text()=='immutable pure helper\n'
            assert not (out/'QUALITY_RECEIPT.json').exists()
            before={p.name:p.read_bytes() for p in out.iterdir()}
            try:E.run()
            except ValueError as exc:assert str(exc)=='PRESERVE_A1_QUALITY_PREVIOUS_ATTEMPT'
            else:raise AssertionError('silent retry accepted')
            assert before=={p.name:p.read_bytes() for p in out.iterdir()}
    return dict(passed=True,intent_and_exposure_precede_score=True,partial_attempt_immutable=True,nonempty_parent_preserved=True,actual_currentY_reads=0,actual_reference_reads=0)
if __name__=='__main__':print(check())
