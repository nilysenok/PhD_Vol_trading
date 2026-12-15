"""Only registered K577 aggregates; forecast archive admission is supplied separately."""
import argparse
from pathlib import Path
import deep_round_audit
import delta_groups562
ROOT=Path(__file__).resolve().parents[1]
def main(approved):
    assert approved,'Wait for separate evaluation signal and archive confirmation'
    assert (ROOT/'proverka/ADMISSION_574.csv').is_file()
    deep_round_audit.audit(574)
    delta_groups562.audit(574,'H573_P22')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation-approved',action='store_true');main(p.parse_args().evaluation_approved)
