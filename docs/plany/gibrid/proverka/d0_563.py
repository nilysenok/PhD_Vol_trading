"""Independent retained D0 audit; explicit evaluation signal required before invocation."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'g006/checks/d0'))
import audit
import compare

def main(approved):
    assert approved,'Wait for separate evaluation signal'
    assert (ROOT/'proverka/ADMISSION_563.csv').is_file()
    assert (ROOT/'proverka/VERDIKT_EARLY_563.md').is_file()
    assert (ROOT/'krug_563/REZ.csv').is_file()
    assert (ROOT/'g006/significance/r563/summary.csv').is_file()
    audit.main((563,));compare.main((563,))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation-approved',action='store_true');main(p.parse_args().evaluation_approved)
