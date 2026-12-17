"""LAST_FINITE21 caller view: no union-grid/carrier metadata is returned."""
from datetime import date,timedelta
from decimal import Decimal,InvalidOperation
from ..source_alfred_bulk_parity.metadata import need,ParityStop
API_VERSION='LAST_FINITE21_V1'
MISSING=('.', '')

def selected_state(cells,vintage,collection_complete,number=Decimal):
    """cells is ONLY the selected vintage column, keyed by observation date."""
    need(collection_complete is True,'NO_COLLECTION: complete selected vintage required')
    try:end=date.fromisoformat(vintage)
    except (ValueError,TypeError) as e:raise ParityStop('bad vintage date') from e
    start=end-timedelta(days=21)
    selected={}
    # Raw date/future gate is complete before any Decimal invocation.
    for key,text in cells.items():
        try:d=date.fromisoformat(str(key))
        except ValueError as e:raise ParityStop('bad observation date') from e
        need(isinstance(text,str),'raw string cell required')
        if d>end:need(text in MISSING,'future selected column nonmissing')
        elif d>=start and text not in MISSING:selected[d]=text
    parsed={}
    for d,text in selected.items():
        try:x=number(text)
        except (InvalidOperation,ValueError) as e:raise ParityStop('invalid finite candidate') from e
        need(x.is_finite(),'non-finite candidate');parsed[d]=x
    latest=max(parsed) if parsed else None
    return dict(api_version=API_VERSION,vintage=vintage,
        known=latest is not None,status='KNOWN_FINITE' if latest else 'NO_FINITE_IN_WINDOW',
        value=parsed[latest] if latest else None,
        observation_date=str(latest) if latest else None,
        age_at_vintage_days=(end-latest).days if latest else None)
