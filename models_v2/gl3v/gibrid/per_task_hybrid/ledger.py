"""Pure typed51-task issue/receipt ledger; no closed archive or model imports."""
from dataclasses import dataclass,replace
from types import MappingProxyType
import math
import numpy as np

NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
TASKS=frozenset((name,h) for name in NAMES for h in (1,5,22))


def stamp(day,phase):
    if type(day) is not int or phase not in ('I09','LATE'):raise ValueError('TYPED_REPLAY_PHASE')
    return day,0 if phase=='I09' else 1


@dataclass(frozen=True)
class Policy:
    features: tuple
    scales: tuple
    kernel: str
    memory_rate: float
    window_days: object
    prior_mass: float
    prior_variance: float
    uncertainty: float
    barrier: float
    min_clusters: int
    block_days: int
    peers: str
    experts: tuple
    allow_error: bool

    def __post_init__(self):
        if not all(isinstance(v,tuple) for v in (self.features,self.scales,self.experts)) or type(self.allow_error) is not bool:raise ValueError('IMMUTABLE_POLICY_FIELDS')
        if len(set(self.experts))!=len(self.experts) or not all(isinstance(x,str) for x in self.experts):raise ValueError('EXPERT_IDS')
        if len(set(self.features))!=len(self.features) or any(type(i) is not int or i<0 for i in self.features):raise ValueError('FEATURES')
        if len(self.scales)!=len(self.features) or not all(math.isfinite(x) and x>0 for x in self.scales):raise ValueError('SCALES')
        if self.kernel not in ('GAUSSIAN','LAPLACE') or self.peers not in ('NONE','SAME_H','ALL'):raise ValueError('POLICY_FAMILY')
        if not math.isfinite(self.memory_rate) or self.memory_rate<0:raise ValueError('MEMORY')
        if self.window_days is not None and (type(self.window_days) is not int or self.window_days<1):raise ValueError('WINDOW')
        if not all(math.isfinite(v) and v>0 for v in (self.prior_mass,self.prior_variance,self.uncertainty,self.barrier)):raise ValueError('PRIOR_ACTION')
        if any(type(x) is not int or x<1 for x in (self.min_clusters,self.block_days)):raise ValueError('CLUSTER_POLICY')


@dataclass(frozen=True)
class Quote:
    task: tuple
    origin: int
    branch: str
    profile: str
    value: object
    version: str
    group: str
    clock: str
    available_day: int
    available_phase: str
    qualified: bool

    def eligible(self,task,origin,branch):
        if type(self.qualified) is not bool or not self.qualified or (self.task,self.origin,self.branch)!=(task,origin,branch):return False
        if self.profile in ('H152','K14','LG') and self.clock!='LATE':return False
        if not all(isinstance(x,str) and x for x in (self.profile,self.version,self.group)):return False
        if self.clock not in ('LATE','I09_HELD'):return False
        if self.clock=='I09_HELD' and stamp(self.available_day,self.available_phase)>stamp(origin,'I09'):return False
        if stamp(self.available_day,self.available_phase)>stamp(origin,'LATE'):return False
        if self.clock=='LATE' and self.available_phase!='LATE':return False
        return math.isfinite(self.value) and self.value>0


@dataclass(frozen=True)
class Issue:
    task: tuple
    origin: int
    branch: str
    context: tuple
    context_version: str
    mark_version: str
    anchor: object


@dataclass(frozen=True)
class Receipt:
    target: int
    known: tuple
    value: object
    valid: bool


class Ledger:
    def __init__(self,context_size):
        self.context_size=context_size;self._issues={};self._receipts={};self._physical={};self._requests=set()

    @property
    def issues(self):return MappingProxyType(self._issues)

    @property
    def receipts(self):return MappingProxyType(self._receipts)

    def issue(self,key,task,origin,branch,context,context_version,mark_version,anchor):
        request=(task,origin,branch)
        if key in self._issues or task not in TASKS or request in self._requests:raise ValueError('ISSUE_ID_TASK_OR_DUPLICATE_REQUEST')
        stamp(origin,'LATE');context=np.asarray(context,float)
        if context.ndim!=1 or len(context)!=self.context_size:raise ValueError('CONTEXT_SCHEMA')
        if not all(isinstance(v,str) and v for v in (branch,context_version,mark_version)):raise ValueError('VERSION_SCHEMA')
        frozen=tuple(float(v) for v in context)
        if anchor is not None:anchor=replace(anchor,value=float(anchor.value))
        self._issues[key]=Issue(task,origin,branch,frozen,context_version,mark_version,anchor);self._requests.add(request)

    def observe(self,key,target,known_day,known_phase,value,valid,anchor_version,mark_version):
        if key not in self._issues or key in self._receipts:raise ValueError('RECEIPT_ID')
        if type(valid) is not bool:raise ValueError('TYPED_QUALITY')
        issue=self._issues[key];known=stamp(known_day,known_phase)
        if type(target) is not int or target<=issue.origin or known<stamp(target,'LATE'):raise ValueError('RECEIPT_CLOCK')
        if mark_version!=issue.mark_version or anchor_version!=(issue.anchor.version if issue.anchor else None):raise ValueError('RECEIPT_VERSION')
        if valid:
            if not math.isfinite(value) or value<=0:raise ValueError('POSITIVE_VALID_MARK')
            physical=(mark_version,issue.task[0],target)
            value=float(value)
            if physical in self._physical and self._physical[physical]!=value:raise ValueError('PHYSICAL_TARGET_CHANGED')
            self._physical[physical]=value
        self._receipts[key]=Receipt(target,known,value if valid else None,valid)

    def mature(self,current):
        rows=[]
        if current.anchor is None:return rows
        for key,receipt in self._receipts.items():
            old=self._issues[key]
            if not receipt.valid or receipt.target>=current.origin or receipt.known>stamp(current.origin,'LATE'):continue
            if old.anchor is None or old.branch!=current.branch or old.context_version!=current.context_version or old.mark_version!=current.mark_version:continue
            if old.anchor.group!=current.anchor.group:continue
            ratio=receipt.value/old.anchor.value
            if not math.isfinite(ratio) or ratio<=0:raise ArithmeticError('RATIO_UNREPRESENTABLE')
            rows.append((old.task,receipt.target,ratio,old.context))
        return rows
