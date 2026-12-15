"""Only registered K590 aggregates, no unregistered JOINT."""
from pathlib import Path
import deep_round_audit,delta_groups562
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 assert (ROOT/'proverka/VERDIKT_EARLY_587.md').exists()
 deep_round_audit.audit(587)
 delta_groups562.audit(587,'H586_P22')
