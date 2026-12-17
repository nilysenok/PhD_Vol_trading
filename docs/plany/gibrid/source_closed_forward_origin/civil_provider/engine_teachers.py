"""Pure receipt-only teacher materializer; no label search, learner or data reader."""
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from math import isfinite
from types import MappingProxyType
from engine_ledger import H, MOSCOW, Request, Stop, canonical, opaque, utc


def quarter(day):
    return day.year, (day.month - 1) // 3 + 1


def quarter_end(key):
    import calendar
    year, q = key
    if not isinstance(year, int) or q not in (1, 2, 3, 4):
        raise Stop('STOP_QUARTER_SCOPE')
    month = 3 * q
    return date(year, month, calendar.monthrange(year, month)[1])


@dataclass(frozen=True)
class TargetReceipt:
    request: Request
    target_day: date
    target_body_sha256: str
    session_clock_sha256: str
    available_from: object


@dataclass(frozen=True)
class Teacher:
    key: tuple
    target_day: date
    denominator_hex: str
    target_hex: str
    ratio_hex: str
    issue_sha256: str
    target_sha256: str
    session_clock_sha256: str


class TeacherMaterializer:
    def __init__(self, provider, admitted_session_clocks=None):
        self.provider = provider
        clocks = {} if admitted_session_clocks is None else admitted_session_clocks
        if not isinstance(clocks, dict):
            raise Stop('STOP_SESSION_CLOCK_BINDING_SCHEMA')
        self.clocks = MappingProxyType({opaque(key): frozenset((tuple(k), str(d)) for k, d in bindings)
                       for key, bindings in clocks.items()})
        self._closed, self._rows, self._seals = set(), (), ()

    def verify(self):
        self.provider._ensure()
        from dataclasses import asdict
        seals = tuple(sha256(canonical(asdict(row))).hexdigest() for row in self._rows)
        if seals != self._seals:
            raise Stop('STOP_TEACHER_MUTATION')

    def close(self, q, cut, packets):
        try:
            return self._close(q, cut, packets)
        except Stop as exc:
            self.provider._failed = str(exc)
            raise

    def _close(self, q, cut, packets):
        self.verify()
        if q in self._closed or (self._closed and q <= max(self._closed)):
            raise Stop('STOP_DUPLICATE_OR_REWOUND_QUARTER')
        utc(cut)
        cut_day = cut.astimezone(MOSCOW).date()
        boundary = datetime.combine(quarter_end(q) + timedelta(days=1), time.min, MOSCOW)
        if utc(cut) != utc(boundary):
            raise Stop('STOP_QUARTER_CUT')
        utc(cut)
        issues = self.provider.ledger.entries()
        received = self.provider.snapshot_receipts()
        present = {key for key, row in received.items() if utc(row.available_from) < utc(cut)}
        known = {key: value for key, value in issues.items() if quarter(value.request.origin) == q}
        eligible = {key for key, issue in known.items() if issue.status == 'OK' and issue.ready
                    and (issue.request.origin, issue.request.name) in present}
        labels = {}
        for packet in packets:
            key = packet.request.key
            if key not in known or key in labels:
                raise Stop('STOP_UNISSUED_OR_DUPLICATE_TARGET')
            if key not in eligible:
                raise Stop('STOP_TARGET_FOR_NONELIGIBLE_ORIGIN')
            if packet.session_clock_sha256 not in self.clocks:
                raise Stop('STOP_UNPROVED_TARGET_SESSION_CLOCK')
            if (key, packet.target_day.isoformat()) not in self.clocks[packet.session_clock_sha256]:
                raise Stop('STOP_TARGET_HORIZON_CLOCK_BINDING')
            opaque(packet.target_body_sha256)
            if utc(packet.available_from) >= utc(cut):
                raise Stop('STOP_UNAVAILABLE_TARGET_RECEIPT')
            if packet.target_day <= packet.request.origin:
                raise Stop('STOP_TARGET_HORIZON_ORDER')
            receipt = received.get((packet.target_day, packet.request.name))
            if receipt is None:
                raise Stop('STOP_TARGET_BAR_UNKNOWN')
            if receipt.body_sha256 != packet.target_body_sha256:
                raise Stop('STOP_TARGET_VERSION_MISMATCH')
            if utc(receipt.available_from) > utc(packet.available_from):
                raise Stop('STOP_TARGET_BEFORE_BAR_DELIVERY')
            labels[key] = packet
        accepted = []
        for key, issue in sorted(known.items()):
            packet = labels.get(key)
            # Missing origin stays UNKNOWN; absence is never called ABSENT.
            if (issue.request.origin, issue.request.name) not in present:
                continue
            if issue.status != 'OK' or not issue.ready or packet is None:
                continue  # Permanent discard at this native quarter close.
            if packet.target_day > quarter_end(q) or packet.target_day >= cut_day:
                continue  # Same strict native target-date cutoff and no cross-quarter bank.
            target = received.get((packet.target_day, issue.request.name))
            if target.value <= 0 or (issue.request.name == 'IRAO' and packet.target_day == date(2015, 1, 20)):
                continue  # Original positive-target/known-defect quality, after receipt only.
            ratio = target.value / issue.denominator
            if not isfinite(ratio) or ratio <= 0:
                raise Stop('STOP_NONFINITE_OR_NONPOSITIVE_TEACHER_RATIO')
            from dataclasses import asdict
            accepted.append(Teacher(key, packet.target_day, issue.denominator_hex,
                float(target.value).hex(), float(ratio).hex(),
                sha256(canonical(asdict(issue))).hexdigest(), target.body_sha256,
                packet.session_clock_sha256))
        from dataclasses import asdict
        self._rows += tuple(accepted)
        self._seals = tuple(sha256(canonical(asdict(row))).hexdigest() for row in self._rows)
        self._closed.add(q)
        return tuple(accepted)

    def rows(self):
        self.verify()
        return self._rows

    def weights(self, h):
        self.verify()
        # Fixed17 measure; no row and no division for n_i=0. No request count enters.
        if h not in H:
            raise Stop('STOP_WEIGHT_HORIZON')
        selected = tuple(row for row in self._rows if row.key[3] == h)
        counts = {name: sum(row.key[2] == name for row in selected) for name in self.provider.names}
        return tuple((row.key, 1.0 / (17 * counts[row.key[2]])) for row in selected)
