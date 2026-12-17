"""HEAD false-grant and exclusive intent fixture; no actual arrays or labels."""
import builtins
from pathlib import Path
from tempfile import TemporaryDirectory


def run():
    original = builtins.__import__
    def deny(name, *args, **kwargs):
        if any(s in name for s in ('numpy', 'pandas', 'pyarrow', 'screen591', 'a1_head_io840', 'a1_fit_math840')):
            raise AssertionError('HEAD_READER_IMPORTED_BEFORE_GRANT:'+name)
        return original(name, *args, **kwargs)
    builtins.__import__ = deny
    try:
        from models_v2.gl3v.gibrid import a1_fit840 as entry
        try:
            entry.run()
        except ValueError as exc:
            assert str(exc) == 'A1_PROCESS_READ_NOT_GRANTED'
        else:
            raise AssertionError('FALSE_HEAD_GRANT_MUST_STOP')
    finally:
        builtins.__import__ = original
    previous = entry.OUT
    try:
        with TemporaryDirectory() as tmp:
            entry.OUT = Path(tmp)
            permit = dict(head_caller_code_lock_sha256='1'*64, process_manifest_sha256='2'*64)
            entry.intent(permit, False)
            entry.intent(permit, True)
            try:
                entry.intent(permit, False)
            except FileExistsError:
                pass
            else:
                raise AssertionError('HEAD_ATTEMPT_MUST_PERSIST_BEFORE_FIRST_FIT')
    finally:
        entry.OUT = previous
    print('PASS: HEAD false grant before readers and exclusive intent; source/labels/fits0')


if __name__ == '__main__':
    run()
