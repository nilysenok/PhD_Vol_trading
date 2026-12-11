"""Semantic teacher-input fingerprint reproducible from saved rate/calendar."""
import pandas as pd
from c104_provenance import selected_digest


def teacher_fingerprint(raw_sha, rates, calendar):
    rate_table = pd.DataFrame(dict(date=pd.DatetimeIndex(rates.index).to_numpy(),
                                  rate=rates.to_numpy(dtype=float)))
    dates = pd.DatetimeIndex(calendar).to_numpy()
    return selected_digest(dict(raw=raw_sha, rates=rate_table, global_calendar=dates))
