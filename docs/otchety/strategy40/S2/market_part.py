"""Fixed-quantity attribution after the booked trades, separate from selection."""
import json
import sys
import numpy as np
from k12dev import HERE,TEMP,attempt,write,panel,sha
from market import index
from rules70 import attribution

if __name__=='__main__':
    name,out=sys.argv[1:]
    with attempt(out,['market_part.py','rules70.py','market.py','CARD70.md']) as dest:
        records=[json.loads(line) for line in (HERE/'journal.jsonl').read_text().splitlines()]
        end,=[r for r in records if r['id']==name and r['state']=='COMPLETE']
        source=TEMP/name/'base.npz'
        assert sha(source)==end['output']['base.npz']
        p=panel()
        index(p)
        with np.load(source) as f:
            report=attribution(p,dict(f))
        write(dest/'market.json',report)
        print(report)
