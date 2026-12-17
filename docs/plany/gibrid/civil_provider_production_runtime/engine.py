"""Import only the sealed, data-free receipt/ledger engine from its fixed path."""
from pathlib import Path
import sys
ENGINE=Path(__file__).resolve().parents[1]/'source_closed_forward_origin/civil_provider'
if str(ENGINE) not in sys.path:sys.path.insert(0,str(ENGINE))
from engine_ledger import Stop,utc,opaque,canonical,MOSCOW,morning,Request
from engine_provider import CivilProvider,BarReceipt
from engine_teachers import TeacherMaterializer,TargetReceipt,quarter_end
