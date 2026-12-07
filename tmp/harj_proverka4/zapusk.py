"""П4: запуск скрипта проверки с записью вывода в tmp/harj_proverka4/out/<имя>.log (хук запрещает tee и перенаправление).

Запуск: python3 tmp/harj_proverka4/zapusk.py glavnyj [p1_bumagi_goda ...]
В журнал пишутся время начала по часам машины, вывод и код возврата. Код возврата обёртки — наибольший из кодов скриптов.
"""
import datetime
import os
import subprocess
import sys

DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(DIR))
os.makedirs(f"{DIR}/out", exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2", PYTHONUNBUFFERED="1")
hud = 0
for imya in sys.argv[1:]:
    t0 = datetime.datetime.now()
    p = subprocess.run([sys.executable, f"{DIR}/{imya}.py"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    txt = p.stdout.decode("utf-8", "replace")
    t1 = datetime.datetime.now()
    shapka = f"# {imya}.py; начало {t0:%d.%m.%Y %H:%M:%S}; конец {t1:%H:%M:%S}; код возврата {p.returncode}\n"
    with open(f"{DIR}/out/{imya}.log", "w", encoding="utf-8") as fh:
        fh.write(shapka + txt)
    print(shapka + txt)
    hud = max(hud, p.returncode)
sys.exit(hud)
