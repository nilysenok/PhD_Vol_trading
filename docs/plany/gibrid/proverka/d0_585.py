"""Only after official K588 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_585/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r585/summary.csv').is_file()
    assert (ROOT/'proverka/VERDIKT_EARLY_585.md').read_text().startswith('# Независимая ранняя проверка')
    audit.OUT=ROOT/'proverka'
    audit.main((585,))
    compare.main((585,))
