"""Explicit recovery invocation, no automatic continuation."""
import json,sys
from .spec import ROOT


def main():
    if '--self-test' in sys.argv:
        from .synthetic import main as test
        test();return
    if '--recover-civil-v2-root-authorized' not in sys.argv:
        raise SystemExit('explicit frozen recovery root grant required; no HTTP')
    from .gates import guard
    binding,provenance=guard()
    from .engine import run
    result=run(ROOT/'work',binding,provenance);print(json.dumps(result,sort_keys=True))
    if not result['transport_metadata_complete']:raise SystemExit(1)


if __name__=='__main__':main()
