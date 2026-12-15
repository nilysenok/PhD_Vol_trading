"""Only registered K581 aggregates; forecast archive admission is supplied separately."""
import argparse
from pathlib import Path
import deep_round_audit
import delta_groups562
ROOT=Path(__file__).resolve().parents[1]
def main(approved,archive577):
    assert archive577,'Wait for independent 577 PASS before JOINT'
    assert approved,'Wait for separate evaluation signal and archive confirmation'
    assert (ROOT/'proverka/ADMISSION_578.csv').is_file()
    deep_round_audit.audit(578)
    delta_groups562.audit(578,'H577_P22')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation-approved',action='store_true');p.add_argument('--archive577-approved',action='store_true');a=p.parse_args();main(a.evaluation_approved,a.archive577_approved)
