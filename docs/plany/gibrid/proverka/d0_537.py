"""Only after official K540 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_537/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r537/summary.csv').is_file()
    assert (ROOT/'proverka/early_537/CHECK_COMPARE.txt').read_text().find('PASS 162')>=0
    audit.main((537,))
    compare.main((537,))
