"""Complete only an explicit genuine composite48 COPY proof graph and DOC."""
import json,hashlib
from pathlib import Path

def copy_doc48(source_cel,target_cel):
 from adapter_recovery48 import A
 source=Path(source_cel).parent/'CEL_KRUG48.md'
 target=Path(target_cel).parent/'CEL_KRUG48.md'
 if target.resolve().is_relative_to(A.ROOT.resolve()):raise ValueError('COPY DOC may not target ROOT')
 if not source.is_file():raise FileNotFoundError('authentic source CEL_KRUG48.md missing; no fallback')
 payload=source.read_bytes();expected=hashlib.sha256(payload).hexdigest()
 if target.exists():
  if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('existing COPY DOC bytes differ')
 else:
  target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as handle:handle.write(payload)
 if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('COPY DOC SHA differs')
 return target

def prepare_copy48(source_cel,target_cel):
 source=Path(source_cel);outcome=source/'outcomes48.json'
 if not outcome.is_file():return None
 if json.loads(outcome.read_text()).get('version')!='composite-recovery48-v1':return None
 from adapter_recovery48 import portable_composite48
 result=portable_composite48(source_cel,target_cel)
 copy_doc48(source_cel,target_cel)
 if (source/'outcomes49.json').is_file():copy_doc49(source_cel,target_cel)
 return result


def copy_doc49(source_cel,target_cel):
 from adapter_recovery48 import A
 source=Path(source_cel).parent/'CEL_KRUG49.md'
 target=Path(target_cel).parent/'CEL_KRUG49.md'
 if target.resolve().is_relative_to(A.ROOT.resolve()):raise ValueError('COPY DOC49 may not target ROOT')
 if not source.is_file():raise FileNotFoundError('authentic source CEL_KRUG49.md missing; no fallback')
 payload=source.read_bytes();expected=hashlib.sha256(payload).hexdigest()
 if target.exists():
  if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('existing COPY DOC49 bytes differ')
 else:
  target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as handle:handle.write(payload)
 if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('COPY DOC49 SHA differs')
 return target
