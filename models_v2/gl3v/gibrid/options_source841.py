"""Cached typed source query projection, no retrieval or model fitting."""
from datetime import date
import json
import numpy as np
from .options_geometry841 import calendar, quote_coordinates


class Cache:
    def __init__(self, provider):
        self.provider, self.rows, self.versions = provider, {}, None

    def one(self, origin):
        key = str(np.datetime64(origin, 'D'))
        if key in self.rows: return self.rows[key]
        state = self.provider.pair(date.fromisoformat(key))
        if state.clock_kind != 'CANONICAL_DATED_REPLAY_ASSUMPTION' or state.first_print_certified:
            raise ValueError('841_SOURCE_CLOCK_SCOPE')
        versions = json.dumps(state.snapshot_versions, sort_keys=True)
        if self.versions is not None and versions != self.versions:
            raise ValueError('841_SOURCE_VERSION_CHANGED')
        self.versions = versions
        known = state.status.value == 'PAIR_SAME_OBSERVATION'
        d = np.datetime64(state.values.observation_date, 'D') if known else np.datetime64('NaT', 'D')
        coordinates, ratio = quote_coordinates(state.values.VIX, state.values.VIX3M) if known else (np.full(2, np.nan), '')
        c = calendar(np.array([origin]), np.array([d]))[0] if known else np.full(4, np.nan)
        value = dict(known=known, coordinates=coordinates, ratio=ratio, c=c, date=d,
            status=state.status.value, coverage=state.window_coverage,
            dates=[str(s.observation_date) if s.observation_date else 'NaT' for s in (state.VIX, state.VIX3M)],
            reasons=[s.eligibility_reason for s in (state.VIX, state.VIX3M)],
            raw_sha=[s.raw_close_sha256 or '' for s in (state.VIX, state.VIX3M)], versions=versions)
        self.rows[key] = value
        return value

    def table(self, origins):
        rows = [self.one(s) for s in origins]
        return dict(known=np.array([r['known'] for r in rows], bool),
            coordinates=np.array([r['coordinates'] for r in rows]).reshape(-1, 2),
            c=np.array([r['c'] for r in rows]).reshape(-1, 4),
            ratio=np.array([r['ratio'] for r in rows]), date=np.array([r['date'] for r in rows], dtype='datetime64[D]'),
            status=np.array([r['status'] for r in rows]), coverage=np.array([r['coverage'] for r in rows]),
            selected_dates=np.array([r['dates'] for r in rows]).reshape(-1, 2),
            reasons=np.array([r['reasons'] for r in rows]).reshape(-1, 2),
            snapshot_versions=np.array([r['versions'] for r in rows]),
            raw_sha=np.array([r['raw_sha'] for r in rows]).reshape(-1, 2))
