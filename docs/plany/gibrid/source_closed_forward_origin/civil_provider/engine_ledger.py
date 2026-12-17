"""Pure immutable issue ledger. No reader, model, source import or fit."""
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timezone
from hashlib import sha256
import json
from math import isfinite
from types import MappingProxyType
from zoneinfo import ZoneInfo

MOSCOW = ZoneInfo('Europe/Moscow')
H = (1, 5, 22)


class Stop(ValueError):
    pass


def utc(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise Stop('STOP_NAIVE_CLOCK')
    return value.astimezone(timezone.utc)


def morning(day):
    if not isinstance(day, date) or isinstance(day, datetime):
        raise Stop('STOP_ORIGIN_DATE')
    return datetime.combine(day, time(9), MOSCOW)


def opaque(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise Stop('STOP_OPAQUE_HASH')
    return value


def canonical(value):
    def convert(item):
        if isinstance(item, datetime):
            return utc(item).isoformat()
        if isinstance(item, date):
            return item.isoformat()
        raise TypeError(type(item).__name__)
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=convert).encode()


@dataclass(frozen=True)
class Request:
    branch: str
    origin: date
    name: str
    h: int

    @property
    def key(self):
        return self.branch, self.origin.isoformat(), self.name, self.h


@dataclass(frozen=True)
class Issue:
    request: Request
    issued_at: datetime
    status: str
    denominator_hex: str
    feature_hash: str
    state_hash: str
    source_hash: str
    parameter_hash: str
    ready: bool

    @property
    def denominator(self):
        return float.fromhex(self.denominator_hex) if self.status == 'OK' else None


class IssueLedger:
    def __init__(self):
        self._data = {}
        self._sealed = {}

    def verify(self):
        if set(self._data) != set(self._sealed):
            raise Stop('STOP_ISSUE_LEDGER_MUTATION')
        for key, raw in self._data.items():
            if not isinstance(raw, bytes) or sha256(raw).hexdigest() != self._sealed[key]:
                raise Stop('STOP_ISSUE_LEDGER_MUTATION')

    def record(self, request, denominator, hashes, ready=True, status='OK', issued_at=None):
        # Old records are private immutable bytes, never caller-owned objects.
        # Full checkpoint verification occurs at morning/teacher boundaries.
        if len(self._data) != len(self._sealed):
            raise Stop('STOP_ISSUE_LEDGER_MUTATION')
        stamp = morning(request.origin) if issued_at is None else issued_at
        if utc(stamp) != utc(morning(request.origin)):
            raise Stop('STOP_NOT_REGISTERED_MORNING')
        if request.h not in H or request.branch not in ('full', 'T2019'):
            raise Stop('STOP_ISSUE_SCOPE')
        for label in ('feature', 'state', 'source', 'parameter'):
            opaque(hashes[label])
        if status == 'OK':
            if not isinstance(denominator, (float, int)) or not isfinite(denominator) or denominator <= 0:
                raise Stop('STOP_NONPOSITIVE_DENOMINATOR')
            encoded = float(denominator).hex()
        else:
            if not status.startswith('STOP_') or denominator is not None:
                raise Stop('STOP_INVALID_TYPED_FAILURE')
            encoded = ''
        issue = Issue(request, stamp, status, encoded, hashes['feature'], hashes['state'],
                      hashes['source'], hashes['parameter'], bool(ready))
        key = request.key
        raw = canonical(asdict(issue))
        digest = sha256(raw).hexdigest()
        if key in self._data:
            if not isinstance(self._data[key], bytes) or sha256(self._data[key]).hexdigest() != self._sealed[key]:
                raise Stop('STOP_ISSUE_LEDGER_MUTATION')
            if self._sealed[key] != digest:
                raise Stop('STOP_DENOMINATOR_OR_ISSUE_REWRITE')
            return self._decode(self._data[key])
        self._data[key], self._sealed[key] = raw, digest
        return self._decode(raw)

    @staticmethod
    def _decode(raw):
        item = json.loads(raw)
        req = item.pop('request')
        req['origin'] = date.fromisoformat(req['origin'])
        item['request'] = Request(**req)
        item['issued_at'] = datetime.fromisoformat(item['issued_at'])
        return Issue(**item)

    def get(self, request):
        self.verify()
        return self._decode(self._data[request.key])

    def entries(self):
        self.verify()
        return MappingProxyType({key: self._decode(raw) for key, raw in self._data.items()})

    def digest(self):
        self.verify()
        return sha256(canonical(sorted((str(k), v) for k, v in self._sealed.items()))).hexdigest()
