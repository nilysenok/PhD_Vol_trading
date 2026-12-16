"""Own-LJ production scaffold. Actual final execution remains blocked."""
import argparse
from .own_lj_prod_gate import preflight,run_registered


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','preflight','run'):modes.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    if args.self_test:
        from .own_lj_prod_synthetic import main as synthetic
        synthetic()
    elif args.preflight:
        preflight();print('PASS semantic production preflight; no source imported')
    else:run_registered()


if __name__=='__main__':main()
