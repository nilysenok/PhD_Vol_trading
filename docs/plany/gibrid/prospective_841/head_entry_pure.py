"""Pure HEAD entry denial and exclusive-intent preservation; no artifact readers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import sys
from models_v2.gl3v.gibrid import options_fit_call841 as entry


def check():
    before=set(sys.modules)
    def reject(_):raise ValueError('PURE_HEAD_DENIED')
    with TemporaryDirectory() as folder,patch.object(entry,'OUT',Path(folder)/'absent'),patch.object(entry,'preflight',reject):
        try:entry.run()
        except ValueError as exc:assert str(exc)=='PURE_HEAD_DENIED'
        else:raise AssertionError('missing head gate')
        assert not entry.OUT.exists()
    assert not {'models_v2.gl3v.gibrid.options_head_io841','models_v2.gl3v.gibrid.options_fit841'}&(set(sys.modules)-before)
    with TemporaryDirectory() as folder,patch.object(entry,'OUT',Path(folder)):
        permit={'scope':'PURE_HEAD','sha':'0'*64};entry.intent(permit,False)
        raw=(entry.OUT/'RUN_INTENT.json').read_bytes();entry.intent(permit,True)
        assert (entry.OUT/'RUN_INTENT.json').read_bytes()==raw
        try:entry.intent(permit,False)
        except FileExistsError:pass
        else:raise AssertionError('prior head attempt overwritten')
        try:entry.intent(dict(permit,sha='1'*64),True)
        except ValueError:pass
        else:raise AssertionError('modified permit accepted')
    print('PASS 841 HEAD deny-before-import/OUT + exclusive intent/readonly preservation; readers 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args();check()
