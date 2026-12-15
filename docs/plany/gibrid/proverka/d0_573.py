"""Only after official K576 release, invoke retained independent D0 code."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

if __name__=='__main__':
    assert (ROOT/'krug_573/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r573/summary.csv').is_file()
    assert (ROOT/'proverka/VERDIKT_EARLY_573.md').read_text().startswith('# Независимая ранняя проверка')
    audit.OUT=ROOT/'proverka'
    audit.main((573,))
    compare.main((573,))
