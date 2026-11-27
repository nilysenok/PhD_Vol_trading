"""Р3-T2H: `T2/FIX/FIX_READY.md` — готовность XGBoost к заморозке по трём горизонтам: три версии (точная, простая, рекомендованная), с калибровкой и без; что нужно для заморозки.
Числа — из сохранённых рядов (`m17_series`, `upr`, `t2h`) и таблиц KAL (`KAL_FULL.csv`, `KAL_SEL.csv`). `--write` | `--check` (ничего не пишет). Манифест заморозки не пишется."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.t2h import simp, simp_out
from models_v2.gl3v.upr import series as userie, spec as S

R = S.R
DOC = S.ROOT / "docs/otchety/gl3v/T2/FIX"
MD = DOC / "FIX_READY.md"
KAL = S.ROOT / "docs/otchety/gl3v/KAL"
GOAL = {1: 0.390, 5: 0.930, 22: 1.100}
F = lambda x, n=4: f"{x:.{n}f}".replace(".", ",")  # noqa: E731
# версия → (id ряда, число входов, id в таблицах KAL: модель, окно) по горизонтам
CELLS = {1: {"exact": ("T2-FULL", 234, "XGB"), "simple": ("T2H.Kv", 8, None)},
         5: {"exact": ("T2-FULL.r2", 234, "XGB"), "simple": ("T2U.Kv.r2", 8, "XGBU")},
         22: {"exact": ("T2-FULL", 234, "XGB"), "simple": ("T2U.Kv", 8, "XGBU")}}
VERIFIED = {  # (h, версия, калибровка?) → статус независимой проверки; источники — VERIFY_FULL.md, KAL/VERIFY_KAL.md
    (1, "exact", False): "воспроизведено (VERIFY_FULL)", (1, "exact", True): "воспроизведено (VERIFY_KAL: XGBoost h1 КЛ2)",
    (5, "exact", False): "воспроизведено (VERIFY_FULL)", (5, "exact", True): "воспроизведено (VERIFY_KAL: XGBoost h5 КЛ4)",
    (5, "simple", False): "воспроизведено (VERIFY_FULL)", (22, "exact", False): "воспроизведено, замечание 1 (VERIFY_FULL: D1 или М17)",
    (22, "simple", False): "воспроизведено, замечание 1 (VERIFY_FULL: D1 или М17)"}


def m17_of(id_: str, h: int) -> float:
    """М17 full 2017–2025 ряда по трём зёрнам (потеря строки — среднее по зёрнам); бумаг ровно 17."""
    L = evalq.align({f"s{i}": d for i, d in enumerate(userie.load(id_, h))})
    L["a"] = L[[c for c in L.columns if c.startswith("s")]].mean(axis=1)
    return float(m17.m17(m17.per_ticker(L, ["a"], S.FULL_YEARS))["a"])


def kal_row(model: str, h: int) -> dict:
    sel = pd.read_csv(KAL / "KAL_SEL.csv").query("model == @model and h == @h").iloc[0]
    full = pd.read_csv(KAL / "KAL_FULL.csv").query("model == @model and h == @h and window == 'full'")
    v = str(sel["selected"])
    hit = full[full["variant"] == v]
    return {"variant": v, "m17": float(hit["M17"].iloc[0]) if len(hit) else None, "changed": bool(sel.get("changed", False)),
            "m17_kl0": float(full["M17_KL0"].iloc[0]) if len(full) else None}


def paths(id_: str, h: int) -> list:
    return S.paths(id_, h)


def sha_short(ps: list) -> str:
    h = hashlib.sha256()
    for p in ps:
        h.update(p.read_bytes())
    return h.hexdigest()


def code_sha(id_: str, h: int) -> str:
    mp = S.meta_path(id_, h)
    return json.loads(mp.read_text())["code_sha"] if mp.exists() else "—"


def version_rows(h: int) -> list:
    rows = []
    for ver, (id_, n_in, km) in CELLS[h].items():
        raw = m17_of(id_, h)
        if ver == "simple" and h == 1:
            k = {"variant": "KL2", "m17": simp_cal_m17(), "changed": False}
        else:
            k = kal_row(km, h)
        vcal = k["variant"]
        cal_val = raw if vcal == "KL0" else k["m17"]
        rows.append({"ver": ver, "id": id_, "n_in": n_in, "raw": raw, "var": vcal, "cal": cal_val, "changed": k["changed"]})
    return rows


def simp_cal_m17() -> float:
    return float(simp.stats_cal()["full"]["b"]["m17"])


def recommend(h: int, rows: list) -> tuple:
    """Рекомендованная версия: h = 1 — по правилу (10) на рядах с КЛ2 (без калибровки правило даёт точную); h = 5, 22 — простая по U_REPORT (отношение ≤ 1,02)."""
    e, s = rows[0], rows[1]
    if h == 1:
        return "простая + КЛ2", "по (10) на рядах с КЛ2 (SIMP_H1); без калибровки — точная"
    return "простая" + ("" if s["var"] == "KL0" else f" + {s['var']}"), f"по (10): отношение простой к точной {F(s['raw'] / e['raw'], 4)} ≤ 1,02 (U_REPORT)"


def tab(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def section(h: int) -> str:
    rows = version_rows(h)
    rec, why = recommend(h, rows)
    goal = GOAL[h]
    lab = {"exact": "точная", "simple": "простая"}
    t = tab(["версия", "ряд", "входов", "М17 без калибровки", "цель", "достигнута", "вариант КЛ (выбор на dev)", "М17 с калибровкой", "достигнута", "проверка (без / с калибровкой)"],
            [[lab[r["ver"]], f"`{r['id']}`", r["n_in"], F(r["raw"]), F(goal, 3), "да" if r["raw"] <= goal else "нет", r["var"], F(r["cal"]), "да" if r["cal"] <= goal else "нет",
              VERIFIED.get((h, r["ver"], False), "нет") + " / " + (VERIFIED.get((h, r["ver"], True), "нет") if r["var"] != "KL0" else "—")] for r in rows])
    ens = ""
    if h == 1:
        k = kal_row("XGBE", 1)
        ens = (f"\n\nСправочно: ансамбль зёрен цикла 3 (`T2-C3-ENS.full`, принят на dev, спецификация ряда T2 остаётся «среднее потерь зёрен»): М17 {F(k['m17_kl0'])}, "
               f"с {k['variant']} {F(k['m17'])}; в сравнении с простой не участвует (другая агрегация зёрен).")
    return f"## h = {h}\n\n{t}\n\n**Рекомендованная:** {rec} — {why}.{ens}"


def freeze_table() -> str:
    out = []
    for h in (1, 5, 22):
        for ver, (id_, _, _) in CELLS[h].items():
            ps = paths(id_, h)
            out.append([h, ver, f"`{id_}`", code_sha(id_, h)[:12], sha_short(ps)[:16]])
    cal = [(1, "XGB", "KL2"), (5, "XGB", "KL4"), (5, "XGBU", "KL1")]
    for h, m, v in cal:
        p = S.R / f"KAL/KAL.{m}.{v}.full.h{h}.parquet"
        out.append([h, "кал.", f"`{p.name}`", "kal (см. KAL.md)", hashlib.sha256(p.read_bytes()).hexdigest()[:16]])
    out.append([1, "простая + КЛ2", f"`{simp.CAL_ID}`", simp.cal_code_sha()[:12], sha_short([simp_out.cal_path(s) for s in S.SEEDS])[:16]])
    return tab(["h", "версия", "ряд", "sha кода (12)", "sha рядов (16, три зерна подряд)"], out)


def build() -> str:
    changed = any(r["changed"] for h in (1, 5, 22) for r in version_rows(h))
    return "\n\n".join([
        "# FIX_READY — XGBoost: готовность к заморозке (лист Р3-T2H)",
        "Статус: сводка, не манифест. Числа — М17 full 2017–2025 (основная агрегация, Д7); цели — Ж-312 (`TARGET`); выбор КЛ — по dev (KAL, толкование (30)); «простая» — правило (10) (U_REPORT, SIMP_H1). "
        "Все цифры full — исследовательские (потолок): подбор и счёт на одних данных, честная половина — dev.",
        section(1), section(5), section(22),
        "## Что нужно для заморозки (манифест пишет дирижёр после коммита)\n\n"
        "1. **Коммит.** Рабочее дерево листа: `models_v2/gl3v/t2h/*`, `docs/otchety/gl3v/T2/HYDR/*`, `T2/FIX/*`, `data/regen/gl3v/T2/T2H.*`, `tests/test_gl3v_t2h_*`, строки реестра `T2H.Kv`, `T2H.Kv.KL2`. Коммит делает дирижёр; sha коммита — в манифест.\n"
        "2. **sha кода** — столбец ниже (из мет рядов); для калиброванных рядов — код `kal` на момент заморозки (пакет правится листом Р3-KAL2, sha в `KAL.md`).\n"
        "3. **sha рядов** — столбец ниже; пересчитать при заморозке (файлы KAL могут быть пересобраны).\n"
        "4. **Независимая проверка** — столбец «проверка» выше. Нет у: h1 простая (обе колонки), h5 простая + КЛ1. По (29) статус «таргет достигнут» без проверки не присваивается.\n"
        "5. **Зависимости.** KAL2 (КЛ6b): " + ("выбор КЛ для XGBoost изменился — пересобрать таблицы." if changed else "выбор КЛ для всех ячеек XGBoost не изменился (`KAL_SEL.csv`, `changed`).") +
        " HYDR (h = 22): запас до цели меньше вклада HYDR — `T2/HYDR/HYDR.md`. Гипотеза цикла 4 Г-T2-22 — не считалась.\n\n" + freeze_table(),
    ]) + "\n"


def main() -> int:
    if sys.argv[1:] == ["--write"]:
        DOC.mkdir(parents=True, exist_ok=True)
        MD.write_text(build(), encoding="utf-8")
        return 0
    if sys.argv[1:] == ["--check"]:
        ok = MD.read_text(encoding="utf-8") == build()
        print("OK" if ok else "РАСХОЖДЕНИЕ")
        return 0 if ok else 1
    raise SystemExit("--write | --check")


if __name__ == "__main__":
    raise SystemExit(main())
