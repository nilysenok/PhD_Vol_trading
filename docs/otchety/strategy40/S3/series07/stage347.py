"""Preserve the 345 timing contrast in every future view count."""
from unittest.mock import patch
import json
import sys
import stage330 as core
from stage330 import a,old
from stage345 import method


def main():
    job=sys.argv.pop(1)
    n,attempt=int(sys.argv[1]),sys.argv[2]
    assert __debug__ and 347<=n<=349 and attempt=='01'
    with core.context(),patch.object(a,'method',method):
        if job=='admit':
            with a.record(n,attempt).open('x') as out:
                print(json.dumps(method(n,attempt),indent=2),file=out)
            return
        assert a.count(n)==1336+27*(n-346)
        if job=='freeze':
            print(len(core.freeze(n)))
        elif job=='flow':
            old.s.main(n,attempt,old.driver7.setup)
        else:
            assert job=='audit'
            import audit7
            assess=audit7.assess
            def wrapped(*args):
                states,files=assess(*args)
                key=f'VERIFY{n}.md'
                files[key]=files[key].replace('python3 -B audit7.py ','python3 -B stage347.py audit ')
                return states,files
            with patch.object(audit7,'assess',wrapped):
                audit7.main(n,attempt)


if __name__=='__main__':
    main()
