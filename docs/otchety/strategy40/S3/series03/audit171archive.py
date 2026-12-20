"""Read-only comparison with all signed decisions in the third series before 172."""
import csv
import hashlib
from collections import Counter
import pin3
from universal3 import HERE,assess,a,decide


def verify():
    path = HERE/'RESULTS.csv'
    raw = b''.join(path.read_bytes().splitlines(keepends=True)[:23])
    assert hashlib.sha256(raw).hexdigest()=='176295f9a8f839bd5348cdc7b76e33267186239db71924f35cce3b5dbd159bf3'
    assert pin3.check()>=22
    totals,final = Counter(),Counter()
    for n,row in enumerate(csv.DictReader(raw.decode().splitlines()),150):
        states,files = assess(n,'01')
        for name,body in files.items():
            text = (HERE/name).read_text()
            assert (text.startswith(body) if name==row['report'] else text==body),name
        for key in ('report','verification'):
            assert a.digest(HERE/row[key])==row[key+'_sha256']
        choice = decide(states,(HERE/row['report']).read_text())
        assert choice==row['decision'],n
        totals.update(states.values())
        final[choice] += 1
    print('Идеи',dict(totals),'круги',dict(final))


if __name__=='__main__':
    verify()
