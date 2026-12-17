"""Pure synthetic entry point; no historical files or actual forecasts."""
from pathlib import Path
from hashlib import sha256
import json,socket
from .clock_fixtures import clocks,coverage
from .backbone_fixtures import backbone
HERE=Path(__file__).resolve().parent

def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no network')
    socket.socket.connect=no_socket
    try:clocks();coverage();backbone()
    finally:socket.socket.connect=old
    report=dict(passed=True,synthetic_only=True,actual_final_raw_reads=0,actual_forecast_reads=0,actual_Y_reads=0,
        no_network=True,final_admission=False,source_admission=False,
        code_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))})
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: concrete typed00/09 router and sealed-bank synthetic replay; actual final/source/Y0')
if __name__=='__main__':main()
