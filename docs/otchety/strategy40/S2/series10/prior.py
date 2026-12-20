"""Immutable prior family. Validate exact table digests and every archived input to the pooled p."""
import csv
import json
import re
from k12dev import TEMP,sha
from .access import FOLDER

DIGESTS=(
    '1fa05a09a9034974891fd34178ee23291a69036415742d6fa584096ee833d757',
    '690a715ef447d4b77a80e4feb26842a9518cb85d2d2e77600950e110dee1741a',
    '605a554c895032b96cb2e4754293305361939dfe7ebfa99c37cad6d5d4dfd015',
    '17052f1218dd45b522f574e8ad055a7ebfb4e492450c95c4f91827f18dce3c29',
    '140fb86844686d33e4f3a227dcb441f032cdd70592149312038126f7d98bdd80',
    '281ef6d87eb424ab012b26f1209395d512260f20a436c348778305b866a2711d',
    '602ffbff2c6c4f47a81eecd18b9de603b578a5beca61bfe5e20611f855e688d8',
    '633f63f05d5c9a297ef9395135df713ae870def964b583d6835799aba8990318',
)


def archived():
    for index,digest in enumerate(DIGESTS,2):
        folder=FOLDER.parent/f'series{index:02}'
        table=folder/'CONCENTRATION.csv'
        assert sha(table)==digest
        c=list(csv.DictReader(table.open()))
        assert len(c)==120
        hashes={r['id']:r['output'] for r in map(json.loads,(folder/'journal.jsonl').read_text().splitlines())
                if r['state']=='COMPLETE'}
        for i,row in enumerate(csv.DictReader((folder/'RESULTS.csv').open())):
            proof=folder/row['verification']
            assert sha(proof)==row['verification_sha256'] and int(row['round'])==i+1
            r,v=re.search(r'расчёт (\w+) и проверка (\w+) завершены',proof.read_text()).groups()
            for source,files in ((r,['summary.json','base.npz','signals.npz']),(v,['audit.json'])):
                for file in files:
                    assert sha(TEMP/source/file)==hashes[source][file]
            a=json.loads((TEMP/v/'audit.json').read_text())
            assert a['source']==r and a['summary']==hashes[r]['summary.json']
            result=json.loads((TEMP/r/'summary.json').read_text())
            assert result['number']==58+(index-1)*40+i
            for record,(k,_,_) in zip(c[3*i:3*i+3],result['pairs']):
                assert (record['run'],record['audit'],record['key'])==(r,v,str(result['number'])+k)
                t=result['scenarios']['base']['tests'][k]
                p=t['blocks']['21']['p'] if t['powered'] else 1.
                assert float(record['p'])==p
                yield p
