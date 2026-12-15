"""Only registered K587 aggregates; forecast archive admission is supplied separately."""
import argparse
from pathlib import Path
import deep_round_audit
import delta_groups562
ROOT=Path(__file__).resolve().parents[1]
def main(approved,archive583):
    assert archive583,'Wait for independent 583 PASS before JOINT'
    assert approved,'Wait for separate evaluation signal and archive confirmation'
    assert (ROOT/'proverka/ADMISSION_584.csv').is_file()
    deep_round_audit.audit(584)
    delta_groups562.audit(584,'H583_P22')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation-approved',action='store_true');p.add_argument('--archive583-approved',action='store_true');a=p.parse_args();main(a.evaluation_approved,a.archive583_approved)
