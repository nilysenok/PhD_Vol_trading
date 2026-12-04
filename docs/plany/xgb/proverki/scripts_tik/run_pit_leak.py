"""Пункт 7: запуск tests/test_pit_v3_leak.py без правки scripts/ и tests/: путь RV1850 подменяется в памяти на существующую копию
(sha256 всех пяти найденных копий одинаков). Запуск: PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 run_pit_leak.py [аргументы теста]"""
import importlib.util, sys
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
COPY = Path("/Users/nilysenok/Developer/PhD_Vol_trading/data/iss_check/rv_1850_noquar.parquet")
assert COPY.exists()
sys.path.insert(0, str(R / "scripts/analysis"))
import m0_pit_lib as L  # noqa: E402
print("RV1850 было:", L.RV1850, "существует:", L.RV1850.exists())
L.RV1850 = COPY
spec = importlib.util.spec_from_file_location("test_pit_v3_leak", R / "tests/test_pit_v3_leak.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.L is L
sys.exit(mod.main())
