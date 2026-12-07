"""В36-PAKET: указатель базовых версий (`BAZOVYE.csv`, `BAZOVYE.md`) и раздел «Базовые версии» для README и записки.

Решение владельца 07.12 (Л-042): базовая h22 — с дивидендным сигналом; без сигнала — строка сравнения; h5 теста 2019 — основное `N+O`, рядом `H5-T3.P.A`.
М17 берётся из файлов потерь пакета (не вписывается руками). Таблицы ≤ 60 знаков.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_nhry import build, losses, spec, t19a
from models_v2.gl3v.lgbm_nhry.texts import DATA, f6, table

BASE = "базовая"
COMP = "сравнение"
# ключ файла -> (роль, короткое имя, цель или None, оговорка)
ROWS = {
    "full_h1": (BASE, "h1 full", 0.370, "цель взята; ряд ворот `H1-N.OBA.P`"),
    "full_h5": (BASE, "h5 full", 0.800, "хуже прежней версии на 0,85 % (0,620229 → 0,625507); пересчёт проверяющего 07–08.12: 5 якорей × 3 зерна переобучены, макс. |Δ ln F| = 0; траектория веса слоя с HAR-J совпала (0 расхождений из 2 325 дат), средний вес 0,1078"),
    "full_h22k1": (BASE, "h22 full с сигналом", 0.850, "цель взята с запасом 3,2 % (в чтении Б 2,8 %); слой K1 над той же основой, что у версии без сигнала"),
    "full_h22": (COMP, "h22 full без сигнала", 0.850, "запас 0,14 %; в чтении Б 0,851982 выше цели; основа — одна реализация неустойчивой конструкции (устойчивая оценка 0,8894)"),
    "T2019_h1": (BASE, "h1 т2019 PO", 0.284, "вид выбран по валидации 2018 (Т79); ряд — повтор прогона, не открытие"),
    "T2019_h1P": (COMP, "h1 т2019 P", 0.284, "рядом с `PO`, для сравнения; повтор прогона"),
    "T2019_h5": (BASE, "h5 т2019 N+O", 0.372, "пятое открытие теста 2019 для h5; правило выбора записано после просмотра годовых чисел 2019 года; запас 0,25 %"),
    "T2019_h5A": (COMP, "h5 т2019 +дообуч. 2018", 0.372, "рядом (с дообучением на 2018 годе); цель не взята (+1,4 %); только строки 2019 года"),
    "T2019_h22k1": (BASE, "h22 т2019 с сигналом", 0.445, "цель 0,445 ставилась версии без сигнала; в файле только 2019 год"),
    "T2019_h22": (COMP, "h22 т2019 без сигнала", 0.445, "в файле только 2019 год"),
}
VERS = {k: spec.GATES[build.KEYS[k]][2] for k in build.KEYS} | {"T2019_h5A": t19a.VERSIYA}
RECORDED = {k: spec.GATES[build.KEYS[k]][3] for k in build.KEYS} | {"T2019_h5A": t19a.RECORDED}
BASE_KEYS = ["full_h1", "full_h5", "full_h22k1", "T2019_h1", "T2019_h5", "T2019_h22k1"]


def _names(key: str) -> dict:
    return t19a.file_names() if key == "T2019_h5A" else build.file_names(key)


def f4(x) -> str:
    return f"{x:.4f}".replace(".", ",")


def rows() -> list:
    out = []
    for key, (role, name, goal, note) in ROWS.items():
        n = _names(key)
        p = pd.read_parquet(spec.OUT / f"{n['pot']}.parquet")
        out.append({"rol": role, "nazvanie": name, "klyuch": key, "versiya": VERS[key], "fajl_ryada": f"{DATA}/{n['ser']}.parquet", "fajl_poteri": f"{DATA}/{n['pot']}.parquet",
                    "cel": goal, "m17_A": losses.m17(p, "A"), "m17_B": losses.m17(p, "B"), "ogovorka": note})
    return out


def validate(rs: list) -> None:
    """Базовых ровно шесть и это `BASE_KEYS` (h22 — с сигналом); М17 равно записанному до шести знаков; файлы существуют."""
    base = [r["klyuch"] for r in rs if r["rol"] == BASE]
    if sorted(base) != sorted(BASE_KEYS):
        raise ValueError(f"базовые версии: {base}, ожидалось {BASE_KEYS}")
    if "K1" not in next(r["versiya"] for r in rs if r["klyuch"] == "full_h22k1") or any(r["rol"] != COMP for r in rs if r["klyuch"] in ("full_h22", "T2019_h22")):
        raise ValueError("h22: базовая — версия с сигналом, без сигнала — сравнение")
    for r in rs:
        if round(r["m17_A"], 6) != RECORDED[r["klyuch"]]:
            raise ValueError(f"{r['klyuch']}: М17 {r['m17_A']:.6f} не равна записанной {RECORDED[r['klyuch']]:.6f}")
        for f in ("fajl_ryada", "fajl_poteri"):
            if not (spec.REPO / r[f]).exists():
                raise ValueError(f"нет файла {r[f]}")


def section(rs: list) -> list:
    """Раздел «Базовые версии» (для README и записки): шесть чисел, строки сравнения, пятое открытие h5 теста 2019."""
    by = {r["klyuch"]: r for r in rs}
    t = ["## Базовые версии", "",
         "Решение владельца 07.12.2026: базовая версия h22 — с дивидендным сигналом (0,8230); версия без сигнала остаётся строкой сравнения с оговорками.",
         "Указатель — `BAZOVYE.csv` / `BAZOVYE.md` (роль, версия, файл ряда, файл потерь, М17 в чтениях А и Б, оговорка). М17 — чтение А; цель / факт:", ""]
    t += table(["версия", "цель", "факт"], [[by[k]["nazvanie"], f6(by[k]["cel"])[:5], f6(by[k]["m17_A"])] for k in BASE_KEYS]) + [""]
    t += ["**Строки сравнения** (не базовые; в чтениях А / Б):", ""]
    t += table(["версия", "А", "Б"], [[r["nazvanie"], f6(r["m17_A"]), f6(r["m17_B"])] for r in rs if r["rol"] == COMP]) + [""]
    t += [f"- h22 без сигнала: запас к цели 0,14 %; в чтении Б {f6(by['full_h22']['m17_B'])} выше цели 0,850; основа — одна реализация неустойчивой конструкции (устойчивая оценка 0,8894).", "",
          f"**h5 теста 2019.** Основное число — {f4(by['T2019_h5']['m17_A'])} (`N+O`); рядом {f4(by['T2019_h5A']['m17_A'])} (`H5-T3.P.A`, с дообучением на 2018 годе).",
          "Это **пятое открытие теста 2019 для h5** (0,4189 → 0,3863 → 0,3778 → 0,3773 → 0,3711); **правило выбора записано после просмотра годовых чисел 2019 года**.",
          "Раскрытые просмотры членов смеси: `N` 0,386252 — то же число, что второе открытие цепочки; `O` 0,365813 — пересчёт проверяющего, первичной записи нет. Тест 2019 больше не открывается.", ""]
    return t


def md_text(rs: list) -> str:
    t = ["# Базовые версии LightGBM для гибрида (указатель; решение владельца 07.12.2026)", ""]
    t += table(["роль", "версия", "А", "Б"], [[r["rol"], r["nazvanie"], f6(r["m17_A"]), f6(r["m17_B"])] for r in rs]) + ["", "Версии, файлы и оговорки:", ""]
    for r in rs:
        t += [f"- **{r['nazvanie']}** ({r['rol']}): `{r['versiya']}`; ряд `{r['fajl_ryada']}`; потери `{r['fajl_poteri']}`. {r['ogovorka']}."]
    t += ["", "Полная таблица — `BAZOVYE.csv`. h5 теста 2019: пятое открытие, правило выбора записано после просмотра 2019 года (см. README)."]
    return "\n".join(t) + "\n"


def write(rs: list | None = None) -> list:
    rs = rs or rows()
    validate(rs)
    spec.DOCS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rs)
    for c in ("m17_A", "m17_B", "cel"):
        df[c] = df[c].map(lambda x: f"{x:.6f}")
    df.to_csv(spec.DOCS / "BAZOVYE.csv", index=False)
    (spec.DOCS / "BAZOVYE.md").write_text(md_text(rs), encoding="utf-8")
    return rs


def check() -> int:
    rs = rows()
    validate(rs)
    for r in rs:
        print(f"ок {r['rol']:9s} {r['klyuch']:12s} {r['versiya']:16s} А {r['m17_A']:.6f} Б {r['m17_B']:.6f}")
    return 0
