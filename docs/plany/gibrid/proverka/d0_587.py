"""Only after official K589 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_587/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r587/summary.csv').is_file()
    assert (ROOT/'proverka/VERDIKT_EARLY_587.md').read_text().startswith('# Независимая ранняя проверка')
    audit.OUT=ROOT/'proverka'
    audit.main((587,))
    compare.main((587,))
