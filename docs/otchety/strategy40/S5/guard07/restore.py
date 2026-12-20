"""One equality test after a byte-preserving move of the wall-clock unit test."""
from guard07.diagnose import ACT,CHECK,DIR,GRANT,PROOF,compare,sha,emit
import os
import sys

INPUTS={
    'guard07/STOP01.md':ACT,
    'guard07/diagnose.py':'bb9f753abfc8dce7e809b0255c5f101b9e63aad081d4617b69ad09677dd0860e',
    'guard07/diff01.jsonl':'e379a79e7af7b672499e11a8c70cdc059c92278b1b98f34bc2c794699042d189',
    'time07/test_s5_pace07.py':'654dea54d513bd3c21bdb6092ecd131f565917437161503de3298b184d4e98a3',
    'time07/__init__.py':sha(b''),
    'pace5.py':'b0bb32cac6b7cdc45bc0fea21022e469031340565959d5c984b7a874e3d8e42f',
}
SOURCE='8f7205bf1013cdc3cbe00e894eb9d0a4c1f614cd7587e63e5c11bc6e2b8f2305'


def bind(root):
    for name,pin in INPUTS.items():
        path=root/name
        if path.is_symlink() or sha(path.read_bytes())!=pin:
            raise ValueError('input '+name)
    if os.path.lexists(root/'test_s5_pace07.py'):
        raise ValueError('duplicate')


def main():
    if sys.argv[1:]!=['01']:
        raise ValueError('version')
    with (DIR/'restore01.jsonl').open('xb') as f:
        emit(f,'START',code=sha((DIR/'restore.py').read_bytes()),grant=GRANT,
             pins=INPUTS,proof=CHECK,required=SOURCE)
        try:
            bind(DIR.parent)
            from s507.check import current,packed
            if PROOF.is_symlink():
                raise ValueError('proof')
            result=compare(PROOF.read_bytes(),current,packed,CHECK)
            bind(DIR.parent)
            if result!=dict(bound=SOURCE,now=SOURCE,differences=[]):
                raise ValueError('binding')
            emit(f,'PASS',**result)
            print(result)
        except BaseException as e:
            emit(f,'ERROR',reason=type(e).__name__)
            raise


if __name__=='__main__':
    main()
