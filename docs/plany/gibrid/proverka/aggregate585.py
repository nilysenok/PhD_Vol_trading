"""Only registered K588 aggregates, no unregistered JOINT."""
from pathlib import Path
import deep_round_audit,delta_groups562
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 assert (ROOT/'proverka/VERDIKT_EARLY_585.md').exists()
 deep_round_audit.audit(585)
 delta_groups562.audit(585,'H584_P22')
