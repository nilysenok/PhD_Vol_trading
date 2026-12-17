"""Explicit full root flag; status/source API never initiates HTTP."""
import json,sys
from pathlib import Path
from .spec import ROOT,batches


def main():
    if '--self-test' in sys.argv:
        from .synthetic import main as test
        test();return
    work=ROOT/'work'
    if '--status' in sys.argv:
        files=list((work/'results').glob('*_C*.json'))
        print(json.dumps(dict(metadata_carriers=len(files),expected=28,network_calls=0)))
        return
    if '--collect-civil-root-authorized' not in sys.argv:
        raise SystemExit('use --self-test/--status or sealed --collect-civil-root-authorized; no automatic HTTP')
    from .gates import guard
    provenance=guard()  # before Session/opener/run intent
    from .engine import run
    result=run(work,batches(),provenance=provenance);print(json.dumps(result,sort_keys=True))
    if not result['transport_metadata_complete']:raise SystemExit(1)


if __name__=='__main__':main()
