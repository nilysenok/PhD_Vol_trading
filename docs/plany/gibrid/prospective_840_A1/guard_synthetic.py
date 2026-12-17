"""Fresh-process fail-before-readers test on default false A1 grant."""
import builtins

original = builtins.__import__
blocked = ('numpy', 'pandas', 'pyarrow', 'screen591', 'a1_process840', 'a1_head840')


def guarded(name, *args, **kwargs):
    if any(part in name for part in blocked):
        raise AssertionError('READER_OR_MODEL_IMPORTED_BEFORE_PURPOSE_GATE:'+name)
    return original(name, *args, **kwargs)


def check():
    builtins.__import__ = guarded
    try:
        from models_v2.gl3v.gibrid.a1_input840 import preflight
        try:
            preflight()
        except ValueError as exc:
            assert str(exc) == 'A1_PROCESS_READ_NOT_GRANTED'
        else:
            raise AssertionError('DEFAULT_FALSE_GRANT_MUST_STOP')
    finally:
        builtins.__import__ = original
    print('PASS: default false gate stops before model/source imports; historical reads0')


if __name__ == '__main__':
    check()
