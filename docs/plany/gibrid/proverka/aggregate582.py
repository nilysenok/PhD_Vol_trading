"""Only registered K585 aggregates; forecast archive admission is supplied separately."""
import argparse
from pathlib import Path
import deep_round_audit
import delta_groups562
ROOT=Path(__file__).resolve().parents[1]
def main(approved,archive581):
    assert archive581,'Wait for independent 581 PASS before JOINT'
    assert approved,'Wait for separate evaluation signal and archive confirmation'
    assert (ROOT/'proverka/ADMISSION_582.csv').is_file()
    deep_round_audit.audit(582)
    delta_groups562.audit(582,'H581_P22')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation-approved',action='store_true');p.add_argument('--archive581-approved',action='store_true');a=p.parse_args();main(a.evaluation_approved,a.archive581_approved)
