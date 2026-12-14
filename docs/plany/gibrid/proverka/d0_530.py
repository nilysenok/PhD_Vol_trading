"""Only after official K533 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_530/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r530/summary.csv').is_file()
    assert (ROOT/'proverka/early_530/CHECK_COMPARE.txt').read_text().find('PASS 162')>=0
    audit.main((530,))
    compare.main((530,))
