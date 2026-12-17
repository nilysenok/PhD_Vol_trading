"""Pure civil requests and append-only receipts. No data adapters or learner."""
from dataclasses import asdict, dataclass
import json
from datetime import date, datetime, timedelta
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from engine_ledger import H, IssueLedger, Request, Stop, canonical, morning, opaque, utc


@dataclass(frozen=True)
class BarReceipt:
    day: date
    name: str
    value: float
    version: str
    body_sha256: str
    available_from: object


class CivilProvider:
    def __init__(self, branch, names, start, stop):
        if branch not in ('full', 'T2019') or len(names) != 17 or len(set(names)) != 17:
            raise Stop('STOP_BRANCH_UNIVERSE')
        if start > stop:
            raise Stop('STOP_SCOPE')
        self._config = branch, tuple(names), start, stop
        self._config_seal = sha256(canonical(self._config)).hexdigest()
        self.ledger = IssueLedger()
        self._bars, self._bar_seals = {}, {}
        self._requested, self._pending, self._last, self._failed = set(), set(), None, None

    @property
    def branch(self): return self._config[0]

    @property
    def names(self): return self._config[1]

    @property
    def start(self): return self._config[2]

    @property
    def stop(self): return self._config[3]

    def _ensure(self, integrity=True):
        if self._failed:
            raise Stop(self._failed)
        if sha256(canonical(self._config)).hexdigest() != self._config_seal:
            raise Stop('STOP_PROVIDER_CONFIG_MUTATION')
        if not integrity:
            return  # Seal accepts no mutable old record; morning/view/teacher verify full checkpoint.
        self.ledger.verify()
        if set(self._bars) != set(self._bar_seals):
            raise Stop('STOP_RECEIPT_MUTATION')
        for key, raw in self._bars.items():
            if not isinstance(raw, bytes) or sha256(raw).hexdigest() != self._bar_seals[key]:
                raise Stop('STOP_RECEIPT_MUTATION')

    def _accept(self, row, issue_day):
        if not isinstance(row, BarReceipt):
            raise Stop('STOP_RECEIPT_SCHEMA')
        if row.name not in self.names or (not isinstance(row.day, date) or isinstance(row.day, datetime)):
            raise Stop('STOP_RECEIPT_SCOPE')
        opaque(row.body_sha256)
        if not isinstance(row.value, (float, int)) or not row.version:
            raise Stop('STOP_RECEIPT_PAYLOAD_CONTRACT')
        if not isfinite(row.value):
            raise Stop('STOP_RECEIPT_PAYLOAD_CONTRACT')
        if utc(row.available_from) >= utc(morning(issue_day)):
            raise Stop('STOP_RECEIPT_NOT_AVAILABLE')
        if row.day >= issue_day:
            raise Stop('STOP_CURRENT_OR_FUTURE_BAR')
        key = row.day, row.name
        body = sha256(canonical(asdict(row))).hexdigest()
        if key in self._bars:
            if body != self._bar_seals[key]:
                raise Stop('STOP_RECEIPT_REVISION')
            return
        previous = [d for d, name in self._bars if name == row.name]
        if previous and row.day < max(previous):
            raise Stop('STOP_LATE_BAR_INSERTION')
        self._bars[key], self._bar_seals[key] = canonical(asdict(row)), body

    def open_day(self, day, arrivals=()):
        try:
            self._ensure()
            expected = self.start if self._last is None else self._last + timedelta(days=1)
            if day != expected or day > self.stop:
                raise Stop('STOP_CIVIL_REQUEST_GAP_OR_SCOPE')
            if self._pending:
                raise Stop('STOP_UNSEALED_REQUEST')
            arrivals = tuple(arrivals)  # Materialize once; generators must not be consumed by validation.
            # Validate entire batch before exposing any new request or state.
            previous_bars, previous_seals = dict(self._bars), dict(self._bar_seals)
            try:
                if not all(isinstance(row, BarReceipt) for row in arrivals):
                    raise Stop('STOP_RECEIPT_SCHEMA')
                for row in sorted(arrivals, key=lambda x: (utc(x.available_from), x.name, x.day, x.version, x.body_sha256)):
                    self._accept(row, day)
            except Exception:
                self._bars, self._bar_seals = previous_bars, previous_seals
                raise
            requests = tuple(Request(self.branch, day, name, h) for name in self.names for h in H)
            self._requested.update(r.key for r in requests)
            self._pending.update(r.key for r in requests)
            self._last = day
            return requests
        except Stop as exc:
            self._failed = str(exc)
            raise

    def seal(self, request, denominator, hashes, ready=True, status='OK'):
        try:
            self._ensure(integrity=False)
            if request.key not in self._requested or request.origin != self._last:
                raise Stop('STOP_UNREQUESTED_OR_LATE_ISSUE')
            issue = self.ledger.record(request, denominator, hashes, ready, status)
            self._pending.discard(request.key)
            return issue
        except Stop as exc:
            self._failed = str(exc)
            raise

    def view(self, day):
        self._ensure()
        if self._last != day:
            raise Stop('STOP_VIEW_NOT_OPEN_ORIGIN')
        return tuple(self._decode(self._bars[key]) for key in sorted(self._bars))

    def present(self, day, name, cut):
        self._ensure()
        raw = self._bars.get((day, name))
        return raw is not None and utc(self._decode(raw).available_from) < utc(cut)

    def receipt(self, day, name):
        self._ensure()
        raw = self._bars.get((day, name))
        return self._decode(raw) if raw is not None else None  # UNKNOWN, never ABSENT.

    @staticmethod
    def _decode(raw):
        item = json.loads(raw)
        item['day'] = date.fromisoformat(item['day'])
        item['available_from'] = datetime.fromisoformat(item['available_from'])
        return BarReceipt(**item)

    def snapshot_receipts(self):
        self._ensure()
        return MappingProxyType({key: self._decode(raw) for key, raw in self._bars.items()})
