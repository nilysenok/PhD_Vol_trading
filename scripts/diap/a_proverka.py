#!/usr/bin/env python3
"""A: одна команда на всю цепочку проверок подхода A (L7 → L6 → сверка таблиц → L9 → тесты). Ничего не пишет.

python3 scripts/diap/a_proverka.py [--limit 600]     — все шаги; --limit — секунд на один шаг
python3 scripts/diap/a_proverka.py --sverka-tablic   — только сверка таблиц l6 и l7 между собой (она же шаг 5)

Шаги по порядку (выход L7 должен быть посчитан: `l7_otbory.py --vyhod docs/plany/diap/vyhod/l7`, около 20 минут):
  1. l7_otbory --bez-rascheta --sverka          V0 = эталон L4 (ничего не пишет)
  2. l7_otbory --bez-rascheta --check           таблицы l7_*.csv и раздел «ocenka» манифеста = пересчёт
  3. l7_otbory --bez-rascheta --proverka-svoda  l7_svod (V0, П1) = tables/l2_svod.csv
  4. l6_a_tablicy --check                       таблицы l6_*.csv = пересчёт, сверка с файлами печати
  5. a_proverka --sverka-tablic                 Шарп при равных весах и по схеме печати V0 в l7_svod = l6_spravochnye, l6_svod (1e-6)
  6. l9_otchet --check                          отчёт OTCHET_A.md = сборка из таблиц
  7. m_proverka --bez-pytest                    цепочка честного отбора (M6a): E1, реестр, таблицы с нуля, мера, ключи входов, даты
                                                (без «отчёт --check» и pytest — шаги 8–9 и 10; без долгих шагов круга 0, M1,
                                                 выборочного пересчёта подтверждений и устойчивости M7 — их гонит полная m_proverka.py;
                                                 подтверждения ключей здесь пересчётом НЕ проверяются — так и пишется в выводе шага)
  8. m_otchet --check                           отчёт ITOG_CHESTNYJ.md / OTCHET_CHESTNYJ.md = сборка из таблиц (секунды; M9a, замечание 3)
  9. m_ustojch --check                          таблицы устойчивости M7 = пересчёт (секунды; M9a, замечание 3)
  10. pytest tests/diap -k "not integr"         тесты без долгого интеграционного (L3, около 3 минут)
Строка на шаг и итог «OK» / «НЕ OK». Код возврата 0 — все шаги OK, 1 — хоть один не OK (шаги идут все, чтобы увидеть полную картину).
Не OK: код шага не 0; шаг не уложился в --limit («превышено время»); нет файла шага (скрипт или тесты) — не пропуск, а красное.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VYHOD = "docs/plany/diap/vyhod/l7"
TABLICY = "docs/plany/diap/tables"
LIMIT_S = 600  # секунд на один шаг: зависший шаг — НЕ OK, а не вечное ожидание
DOPUSK = 1e-6


def shagi():
    """Список (название, команда) в порядке выполнения; команды — от корня копии."""
    py, s = sys.executable, "scripts/diap"
    l7 = [py, f"{s}/l7_otbory.py", "--vyhod", VYHOD, "--bez-rascheta"]
    return [("l7 --bez-rascheta --sverka", l7 + ["--sverka"]),
            ("l7 --bez-rascheta --check", l7 + ["--check"]),
            ("l7 --bez-rascheta --proverka-svoda", l7 + ["--proverka-svoda"]),
            ("l6 --check", [py, f"{s}/l6_a_tablicy.py", "--check"]),
            ("сверка таблиц l6 и l7", [py, f"{s}/a_proverka.py", "--sverka-tablic"]),
            ("l9 --check", [py, f"{s}/l9_otchet.py", "--check"]),
            ("m_proverka --bez-pytest", [py, f"{s}/m_proverka.py", "--bez-pytest", "--bez-otcheta", "--bez-dolgih"]),
            ("m_otchet --check", [py, f"{s}/m_otchet.py", "--check"]),
            ("m_ustojch --check", [py, f"{s}/m_ustojch.py", "--check"]),
            ("pytest tests/diap -k 'not integr'", [py, "-m", "pytest", "tests/diap", "-q", "-k", "not integr", "-p", "no:cacheprovider"])]


def net_fajlov(cmd, root):
    """Файлы шага (скрипты и каталог тестов, пути от корня), которых нет: шаг без файла — НЕ OK, а не пропуск."""
    fajly = [x for x in cmd if (x.endswith(".py") and not Path(x).is_absolute()) or x == "tests/diap"]
    return [x for x in fajly if not (root / x).exists()]


def vypolnit_shag(cmd, root, env, run, limit):
    """(ok, подробность, вывод): код 0 — ok; превышение времени и отсутствие файла — не ok с названной причиной."""
    net = net_fajlov(cmd, root)
    if net:
        return False, f"нет файла {', '.join(net)}", ""
    try:
        r = run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return False, f"превышено время: больше {limit} с", ""
    return r.returncode == 0, f"код {r.returncode}", (r.stdout or "") + (r.stderr or "")


def zapustit(spisok, root=ROOT, run=subprocess.run, limit=LIMIT_S):
    """Выполнить шаги; печатает строку на шаг и итог. Возвращает код возврата (0 — все OK, 1 — иначе)."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}  # ничего не пишем: ни pyc, ни кэш pytest
    plohie = []
    for imya, cmd in spisok:
        t0 = time.time()
        ok, detal, vyvod = vypolnit_shag(cmd, root, env, run, limit)
        print(f"{'OK' if ok else 'НЕ OK'}: {imya} ({detal}, {time.time() - t0:.0f} с)", flush=True)
        if not ok:
            plohie.append(imya)
            if vyvod.strip():
                print("    " + "\n    ".join(vyvod.strip().splitlines()[-6:]), flush=True)
    print("OK" if not plohie else f"НЕ OK: {', '.join(plohie)}")
    return 0 if not plohie else 1


def sverit_tablicy(katalog=ROOT / TABLICY, dopusk=DOPUSK):
    """Шарп V0 в l7_svod.csv: при равных весах (sharpe_ew) = l6_spravochnye (ravnye_17), по схеме печати (sharpe_pechat) = l6_svod
    (sharpe_skhema_pechati); оба периода, обе стратегии. Возвращает (строки отчёта, список расхождений)."""
    import pandas as pd
    l7 = pd.read_csv(katalog / "l7_svod.csv")
    l7 = l7[l7["variant"] == "V0"].set_index(["period", "strategiya"])
    sp = pd.read_csv(katalog / "l6_spravochnye.csv")
    sp = sp[sp["tip"] == "ravnye_17"].set_index(["period", "strategiya"])["sharpe_stavka"]
    sv = pd.read_csv(katalog / "l6_svod.csv")
    sv = sv[sv["pokazatel"] == "sharpe_skhema_pechati"].set_index(["period", "strategiya"])["vosproizvedeno"]
    info, bad = [], []
    for per in ("P1", "P2"):
        for st in ("S5", "S6"):
            for imya, a, b in (("равные веса", l7["sharpe_ew"], sp), ("схема печати", l7["sharpe_pechat"], sv)):
                if (per, st) not in a.index or (per, st) not in b.index:
                    bad.append(f"{per} {st} {imya}: нет строки в l7_svod или в таблице l6")
                    continue
                x, y = float(a[(per, st)]), float(b[(per, st)])
                info.append(f"{per} {st} {imya}: l7 {x:.6f}, l6 {y:.6f}")
                if not abs(x - y) <= dopusk + 1e-12:
                    bad.append(f"{per} {st} {imya}: l7 {x:.6f} ≠ l6 {y:.6f}")
    return info, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=float, default=LIMIT_S, help="секунд на один шаг (по умолчанию 600)")
    ap.add_argument("--sverka-tablic", action="store_true", help="только сверка таблиц l6 и l7 между собой")
    a = ap.parse_args(argv)
    if a.sverka_tablic:
        try:
            info, bad = sverit_tablicy()
        except (OSError, KeyError, ValueError) as e:
            info, bad = [], [f"таблицы не читаются: {type(e).__name__}: {e}"]
        print("\n".join(info + bad))
        print("OK" if not bad else "РАСХОЖДЕНИЕ")
        return 1 if bad else 0
    return zapustit(shagi(), limit=a.limit)


if __name__ == "__main__":
    sys.exit(main())
