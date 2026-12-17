"""Fresh false QUALITY grant blocks numerical/current-label imports."""
import builtins


def run():
    original = builtins.__import__
    def deny(name, *args, **kwargs):
        if any(s in name for s in ('numpy', 'pandas', 'pyarrow', 'screen591', 'a1_quality_io840', 'a1_quality_math840')):
            raise AssertionError('QUALITY_READER_BEFORE_GRANT:'+name)
        return original(name, *args, **kwargs)
    builtins.__import__ = deny
    try:
        from models_v2.gl3v.gibrid.a1_evaluate840 import run as release
        try:
            release()
        except ValueError as exc:
            assert str(exc) == 'A1_QUALITY_READ_NOT_GRANTED'
        else:
            raise AssertionError('QUALITY_MUST_DEFAULT_STOP')
    finally:
        builtins.__import__ = original
    print('PASS: qualityfalse before numerical/ref/target imports; actualreads0')


if __name__ == '__main__':
    run()
