"""Re-run aggregate controls and verify the three edits after the wording change."""
import hashlib, runpy
from pathlib import Path
runpy.run_path('proverka/svodka582_584_audit.py',run_name='__main__')
for filename in ('SVODKA_582_584.md','OTCHET_krugi_582_584.md','deep_583/ANALIZ.md'):
    src=Path(filename).read_bytes()
    wording=' '.join(src.decode('utf-8').split())
    assert wording.count('на 0,004504 в целом. Выигрыш есть в каждом из девяти лет и у всех 17 бумаг.')==1,filename
    print(hashlib.sha256(src).hexdigest(),filename)
print('PASS corrected aggregate vs group wording in all three texts')
