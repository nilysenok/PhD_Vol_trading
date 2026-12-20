import json
from unittest.mock import patch
import pytest
import stage330 as trial
from stage330 import a


def test_reconcile():
    with trial.context():
        assert a.count(329)==858 and a.count(330)==885
        with patch.object(a.clock,'spec',side_effect=AssertionError):
            for n in range(330,350):
                view=a.method(n,'01')
                assert not view['spec'] and view['family']=='internal'
                assert len(view['previews'])==(30 if 338<=n<=343 else 27)
        with pytest.raises(AssertionError):
            a.clock.load('bank',None)


def test_absent(tmp_path):
    with trial.context():
        for n in trial.VOLUME:
            with pytest.raises(AssertionError):
                trial.freeze(n)
        with pytest.raises(AssertionError):
            trial.before(330,tmp_path,None,(a.clock.LAST,),{},None)
        guard=trial.Internal(330,'01',tmp_path,dict())
        with pytest.raises(AssertionError):
            guard.use(lambda f:True)


def test_active(tmp_path):
    with trial.context(),patch.object(trial.old.s,'ROOT',tmp_path),patch.object(a,'HERE',tmp_path):
        view=a.method(330,'01')
        file=a.record(330,'01')
        file.write_text(json.dumps(view))
        folder=tmp_path/'330'/'01'
        folder.mkdir(parents=True)
        record=dict(number=330,attempt='01',event='START',files={file.name:trial.flow7.digest(file)},
                    external=view)
        (folder/'journal.jsonl').write_text(json.dumps(record)+'\n')
        guard=trial.Internal(330,'01',folder,record)
        with patch.object(a,'CURRENT',guard):
            with pytest.raises(AssertionError):
                guard.use(lambda f:f(a.clock.LAST))
            assert guard.started is False
            result=guard.use(lambda f:trial.before(330,folder,f,(a.clock.LAST,),{},None))
            assert not result['features'] and guard.started is False
            with (folder/'journal.jsonl').open('a') as log:
                print(json.dumps(dict(event='STOP')),file=log)
            with pytest.raises(AssertionError):
                guard.use(lambda f:True)
            assert guard.started is False
