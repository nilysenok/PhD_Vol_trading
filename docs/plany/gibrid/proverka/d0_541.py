"""Only after official K541 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_541/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r541/summary.csv').is_file()
    assert (ROOT/'proverka/CHECK_EARLY_COMPARE_541.txt').read_text().find('PASS 162')>=0
    audit.main((541,))
    compare.main((541,))
