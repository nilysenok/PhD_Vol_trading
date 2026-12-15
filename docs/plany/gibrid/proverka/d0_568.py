"""Only after official K571 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_568/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r568/summary.csv').is_file()
    assert (ROOT/'proverka/CHECK_EARLY_COMPARE_568.txt').read_text().find('accepted 0')>=0
    audit.OUT=ROOT/"proverka"/"D0_568"
    audit.OUT.mkdir(exist_ok=True)
    audit.main((568,))
    compare.main((568,))
