"""Общий независимый контур К520, без импорта реализации гибрида."""
from pathlib import Path
import sys
import argparse
from unittest.mock import patch
import pandas as pd

HERE=Path(__file__).resolve().parent
DOC=HERE.parents[2]
CHECKS=DOC/'proverka'
sys.path.insert(0,str(CHECKS))


def registered():
    assert (DOC/'kartochki/K520_krug517.md').is_file()
    assert (DOC/'krug_517/REZ.csv').is_file()


def d0():
    registered()
    assert (DOC/'g006/significance/r517/summary.csv').is_file()
    sys.path.insert(0,str(HERE.parent/'d0'))
    import audit
    import compare
    assert compare.a is audit
    audit.OUT=HERE
    audit.main((517,))
    compare.main((517,))


def deep():
    registered()
    import deep_round_audit
    assert (DOC/'deep_517/REGISTER.csv').is_file()
    original=pd.DataFrame.to_csv
    def save_to_local(df,path,*a,**kw):
        assert Path(path)==CHECKS/'DEEP_NUMERICAL_517.csv'
        return original(df,HERE/Path(path).name,*a,**kw)
    with patch.object(pd.DataFrame,'to_csv',save_to_local):
        deep_round_audit.audit(517)


def report():
    registered()
    assert (DOC/'krug_517/OTCHET.md').is_file()
    import report_tables
    report_tables.audit()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['d0','deep','report'])
    args=parser.parse_args()
    globals()[args.stage]()
