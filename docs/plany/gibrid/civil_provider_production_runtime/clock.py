"""Distinct fit/close midnight and issue09 barriers; no ingestion-time inference."""
from dataclasses import dataclass
from datetime import date,datetime,time,timezone
from enum import Enum
from .engine import Stop,utc,MOSCOW

class Kind(str,Enum):
    CLOSE00='CLOSE00'
    FIT00='FIT00'
    ISSUE09='ISSUE09'

@dataclass(frozen=True)
class Barrier:
    kind:Kind
    day:date
    def __post_init__(self):
        if not isinstance(self.kind,Kind) or not isinstance(self.day,date) or isinstance(self.day,datetime):raise Stop('STOP_TYPED_BARRIER')
    @property
    def at(self):return datetime.combine(self.day,time(9 if self.kind==Kind.ISSUE09 else 0),MOSCOW)
    @property
    def receipt_cut_utc(self):return utc(self.at)

class Policy(str,Enum):
    DATED='DATED_DAILYBAR_REPLAY_V1'
    RECEIPT='OBSERVED_RECEIPT_CLOCK_V1'
