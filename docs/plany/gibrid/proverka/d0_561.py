"""Only after official K562 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_561/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r561/summary.csv').is_file()
    assert (ROOT/'proverka/CHECK_EARLY_COMPARE_561_CORE.txt').read_text().find('PASS validation 162')>=0
    audit.main((561,))
    compare.main((561,))
