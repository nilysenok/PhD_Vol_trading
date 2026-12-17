"""One separately authorized civil recovery; old collector and work are immutable."""
from pathlib import Path
from ..source_alfred_bulk_civil.spec import (url,payload,artifact_allowed,batches,SERIES,
    FORM_CAP,ZIP_CAP,REDIRECT_CAP,UNZIP_CAP,FORM_RESERVE,BATCH_RESERVE)
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'source_alfred_bulk_civil/work'
TOTAL_CAP,REQUEST_CAP=12096108,44
REUSED=('VIXCLS_C01','VIXCLS_C02','VIXCLS_C03','VXVCLS_C01','VXVCLS_C02','VXVCLS_C03','VXVCLS_C04')
RETRY='VIXCLS_C04'


def remaining():
    rows=[r for r in batches() if r['batch_id'] not in REUSED]
    assert len(rows)==21 and sum(r['batch_id']==RETRY for r in rows)==1
    return rows
