"""One retry of the identical request after a disconnect before HTTP."""
from source import sources, digest
from pathlib import Path
import json

root = Path(__file__).parent
for line in Path('FROZEN_1.sha256').read_text().splitlines():
    d,p=line.split()
    assert digest(Path(p).read_bytes())==d
ref=Path('run.py').read_text()
assert digest(ref.encode())=='6c6f6b9de3e0f41ce69b3e1e53d6cddb89b182b2c4ad568024141dec47f3f4be'
exec(ref.split("with open('events.jsonl'")[0])
pending={day for day, state, cause in map(json.loads,open('events.jsonl'))
         if state=='unavailable' and cause.startswith('RemoteDisconnected(')}
with open('events_repeat.jsonl','x',buffering=1) as log:
    for row in sources():
        if row[0] in pending:
            process(row,log)
            time.sleep(1)
