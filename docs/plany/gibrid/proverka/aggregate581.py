"""Registered K584 DEEP/JOINT; 580 remains a diagnostic member only."""
import argparse
from pathlib import Path
import deep_round_audit,delta_groups562
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--boundary580-acknowledged',action='store_true');args=p.parse_args()
 assert args.boundary580_acknowledged
 assert (ROOT/'g006/knowledge/BOUNDARY580.md').exists()
 assert (ROOT/'proverka/VERDIKT_EARLY_581.md').exists()
 assert (ROOT/'proverka/VERDIKT_579.md').exists() and (ROOT/'proverka/VERDIKT_580.md').exists()
 deep_round_audit.audit(581)
 delta_groups562.audit(581,'H580_P22')
