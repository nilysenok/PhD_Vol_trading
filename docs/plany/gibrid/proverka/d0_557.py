"""Only after official K557 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_557/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r557/summary.csv').is_file()
    log=(ROOT/'proverka/CHECK_EARLY_COMPARE_557.txt').read_text()
    assert 'PASS validation 162' in log and 'PASS independent early K560 comparisons only' in log
    audit.main((557,))
    compare.main((557,))
