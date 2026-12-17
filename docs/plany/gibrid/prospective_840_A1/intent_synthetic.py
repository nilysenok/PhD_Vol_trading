"""Attempt marker fixture only; no source/model/panel imports."""
from pathlib import Path
from tempfile import TemporaryDirectory
from models_v2.gl3v.gibrid.a1_screen840 import run_intent


def run():
    permit = dict(endpoints=['2016-12-31', '2018-12-31'], auth_sha256='1'*64,
                  source_code_lock_sha256='2'*64, keys_verdict_sha256='3'*64)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        run_intent(out, permit, '4'*64, False)
        assert [p.name for p in out.iterdir()] == ['RUN_INTENT.json']
        run_intent(out, permit, '4'*64, True)
        try:
            run_intent(out, permit, '4'*64, False)
        except FileExistsError:
            pass
        else:
            raise AssertionError('FAILED_BEFORE_FIRST_NPZ_MUST_NOT_RESTART')
        try:
            run_intent(out, dict(permit, auth_sha256='5'*64), '4'*64, True)
        except ValueError as exc:
            assert str(exc) == 'A1_RUN_INTENT_CHANGED'
        else:
            raise AssertionError('ALTERED_INTENT_MUST_STOP')
    print('PASS: exclusive attempt beforefirstNPZ/replay/changedpurposeSTOP; source/modelimports0')


if __name__ == '__main__':
    run()
