"""Authenticated local CHECK receipt only. No path to 1734 archives."""
import json

from r05_adapter import HERE, require
from r05_projection import pinned, unique

RECEIPT = '7bf2eea0cc4db27d72258b9cbd05dc80ec553125cbb96a6fa7185b3c9d2d66c6'
AUX_SHA = 'd6f2695a01c9ad52298620f739152c3dc73fabb09b05aceec80f188f8cb41ae8'


def pins1734():
    raw = pinned(HERE.parent, 'R_1734_01.jsonl', RECEIPT)
    start, passed = (json.loads(row, object_pairs_hook=unique) for row in raw.splitlines())
    require(start['event'] == 'START' and passed['event'] == 'PASS'
            and all(r['archive'] == 'diap_s5_1734_R_independent_01' and r['calls'] == 0
                    for r in (start, passed)), 'scope of receipt')
    require(passed['inputs_sha256'] == passed['manifest_sha256'] == AUX_SHA, '1734 input bindings')
    return dict(inputs=AUX_SHA, manifest=AUX_SHA)
