"""Metadata-only fixed pilot identity; never opens source observation bodies."""
from pathlib import Path
from hashlib import sha256
from datetime import date,timedelta
import json,re
from ..source_alfred_bulk_parity.metadata import need,Schema
SERIES='VXVCLS'
VINTAGES=('2014-06-07','2018-01-03')


def reference_metadata(path,expected_sha256):
    blob=Path(path).read_bytes();need(sha256(blob).hexdigest()==expected_sha256,'reference bindings SHA')
    root=json.loads(blob);need(root.get('metadata_only') is True and root.get('numeric_values_read') is False,'metadata scope')
    refs=root['references'];need(len(refs)==2 and {r['vintage'] for r in refs}==set(VINTAGES),'reference pair')
    for r in refs:
        need(r['series']==SERIES and r['observation_end']==r['vintage'],'reference series/end')
        need(r['observation_start']==str(date.fromisoformat(r['vintage'])-timedelta(days=21)),'full source windows')
        for k in ('body_sha256','source_metadata_sha256'):need(re.fullmatch('[a-f0-9]{64}',r[k]) is not None,'reference digest')
    return refs

# Descriptive schema from first download_metadata, not numeric admission.
# Runtime CSV values remain closed until the root's explicit offline parity grant.
METADATA_SCHEMA=Schema(SERIES,VINTAGES,'2014-05-17','2018-01-03',
    'README.txt','vintages_starting_2014-06-07.csv')
ACTUAL_NUMERIC_ADMISSION=False
