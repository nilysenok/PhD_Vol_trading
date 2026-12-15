"""Only registered K566 aggregates; forecast archive admission is supplied separately."""
import argparse
from pathlib import Path
import deep_round_audit
import delta_groups563
ROOT=Path(__file__).resolve().parents[1]
def main(approved):
    assert approved,'Wait for separate evaluation signal and archive confirmation'
    assert (ROOT/'proverka/ADMISSION_563.csv').is_file()
    deep_round_audit.audit(563)
    delta_groups563.audit(563,'H562_P22')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation-approved',action='store_true');main(p.parse_args().evaluation_approved)
