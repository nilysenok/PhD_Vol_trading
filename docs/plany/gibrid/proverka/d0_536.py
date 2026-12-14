"""Only after official K536 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_536/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r536/summary.csv').is_file()
    assert (ROOT/'proverka/CHECK_EARLY_COMPARE_536.txt').read_text().find('PASS 162')>=0
    audit.main((536,))
    compare.main((536,))
