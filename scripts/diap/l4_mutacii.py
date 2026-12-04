#!/usr/bin/env python3
"""L4: подложенные ошибки в l4_b_pechat.py / l4_svod.py / pereschet.py. Копия scripts/diap и tests/diap
во временном каталоге (данные — симлинком), портится копия; исходная — зелёная, каждая мутация — красная.
python3 scripts/diap/l4_mutacii.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P, S = "scripts/diap/l4_b_pechat.py", "scripts/diap/l4_svod.py"
MUTACII = [
    ("M1 знак показателя f", P, "GAMMA = 0.5\nSPAN", "GAMMA = -0.5\nSPAN"),
    ("M2 f применён к позиции, но не к доходности", P,
     'd["daily_gross_return"] = d["daily_gross_return"] * d["f"]', "pass"),
    ("M3 дыра прогноза обнуляет позицию", P, 'd["f"] = d["f"].fillna(1.0)', 'd["f"] = d["f"].fillna(0.0)'),
    ("M4 опорная медиана по всей истории, не по 2022–2025", P,
     'REF_FROM, REF_TO = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")',
     'REF_FROM, REF_TO = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-12-31")'),
    ("M5 в таблицу вместо B печати берётся B из v4_1", S,
     'out[(st, "B")] = B.vosstanovit_B(',
     'out[(st, "B")] = out[(st, "B_v41")]  # мутация\n        _ = B.vosstanovit_B('),
    ("M6 сверка считает совпадение по знаку, не по значению", P,
     'diff = (both["position_n"] - both["position_f"]).abs()',
     'diff = (np.sign(both["position_n"]) - np.sign(both["position_f"])).abs()'),
    ("M7 EWM по ln σ заменён на сырой ряд", P,
     'v["e"] = v.groupby("ticker")["ls"].transform(lambda x: x.ewm(span=SPAN, min_periods=1).mean())',
     'v["e"] = v["ls"]'),
]


def kopiya():
    tmp = Path(tempfile.mkdtemp(prefix="l4_mut_"))
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    shutil.copytree(ROOT / "scripts/diap", tmp / "scripts/diap", ignore=ign)
    (tmp / "tests/diap").mkdir(parents=True)
    shutil.copy(ROOT / "tests/diap/test_l4_b_svod.py", tmp / "tests/diap/test_l4_b_svod.py")
    (tmp / "moex_volatility").symlink_to(ROOT / "moex_volatility")
    return tmp


def prognat(tmp):
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/diap/test_l4_b_svod.py", "-q", "-x",
                        "-p", "no:cacheprovider"], cwd=tmp, capture_output=True, text=True)
    out = r.stdout.strip().splitlines()
    return r.returncode, out[-1] if out else r.stderr[-200:]


def main():
    tmp = kopiya()
    kod, itog = prognat(tmp)
    print(f"исходная копия: код {kod}: {itog}")
    if kod != 0:
        return 1
    zhivye = []
    for nazv, fajl, staroe, novoe in MUTACII:
        p = tmp / fajl
        text = p.read_text()
        assert staroe in text, f"{nazv}: фрагмент не найден в {fajl}"
        p.write_text(text.replace(staroe, novoe, 1))
        kod, itog = prognat(tmp)
        p.write_text(text)
        print(f"{nazv}: {'ПОЙМАНА' if kod != 0 else 'НЕ ПОЙМАНА'} ({itog})")
        if kod == 0:
            zhivye.append(nazv)
    shutil.rmtree(tmp)
    print("ИТОГ:", "все мутации пойманы" if not zhivye else f"не пойманы: {zhivye}")
    return 1 if zhivye else 0


if __name__ == "__main__":
    sys.exit(main())
