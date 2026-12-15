"""Only registered K583 aggregates; forecast archive admission is supplied separately."""
import argparse
from pathlib import Path
import deep_round_audit
import delta_groups562
ROOT=Path(__file__).resolve().parents[1]
def main(approved,archive579):
    assert archive579,'Wait for independent 579 PASS before JOINT'
    assert approved,'Wait for separate evaluation signal and archive confirmation'
    assert (ROOT/'proverka/ADMISSION_580.csv').is_file()
    deep_round_audit.audit(580)
    delta_groups562.audit(580,'H579_P22')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation-approved',action='store_true');p.add_argument('--archive579-approved',action='store_true');a=p.parse_args();main(a.evaluation_approved,a.archive579_approved)
