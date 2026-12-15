"""Only registered K582 aggregates, no unregistered JOINT."""
from pathlib import Path
import deep_round_audit,delta_groups562
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 assert (ROOT/'proverka/VERDIKT_EARLY_579.md').exists()
 deep_round_audit.audit(579)
 delta_groups562.audit(579,'H578_P22')
