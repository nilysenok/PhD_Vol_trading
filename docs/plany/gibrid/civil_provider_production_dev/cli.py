"""DEV only; no source/model imports before explicit purpose preflight."""
import argparse
from .guard import Stop,preflight

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','preflight','run','validate'):g.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    if a.self_test:
        from .pure import main as pure
        pure();return
    permit=preflight()
    if a.preflight:return
    if a.validate:
        from .validate import validate
        validate(permit)
    else:
        from .primary import run
        run(permit)
if __name__=='__main__':
    try:main()
    except Stop as e:raise SystemExit(str(e))
