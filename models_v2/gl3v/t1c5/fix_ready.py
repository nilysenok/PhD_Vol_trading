"""T1: готовность HAR-J к заморозке — генератор docs/otchety/gl3v/T1/FIX/FIX_READY.md (образец — T2/FIX/FIX_READY.md). python3 -m models_v2.gl3v.t1c5.fix_ready --write | --check
Сводка, не манифест (манифест пишет дирижёр после коммита). Числа берутся из таблиц U5/U6/C5 и рядов; статусы проверки — из VERIFY_*.md (константы ниже, источник указан)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t1 import engine

R = engine.ROOT / "docs/otchety/gl3v"
OUT = R / "T1/FIX/FIX_READY.md"
KAL_FULL = R / "KAL/KAL_FULL.csv"
c = lambda x, d=4: f"{x:.{d}f}".replace(".", ",")
md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])
V_FULL = "воспроизведено (VERIFY_FULL)"
V_KAL5 = "воспроизведено (VERIFY_KAL: HAR-J h5 КЛ1)"
V_SIMP = "воспроизведено (VERIFY_R3_SIMP)"
SER = {  # (ключ) -> (id в реестре, файл ряда)
    ("1", "FINAL"): ("T1-FULL-FINAL", engine.OUT / "T1-FULL-FINAL_h1.parquet"), ("1", "K6x0"): ("T1U.K6x0", engine.ROOT / "data/regen/gl3v/U/T1U.K6x0_h1.parquet"),
    ("5", "FINAL"): ("T1-FULL-FINAL", engine.OUT / "T1-FULL-FINAL_h5.parquet"), ("5", "K6x0"): ("T1-U5-K6x0", engine.OUT / "T1-U5-K6x0_h5.parquet"),
    ("5", "HARC"): ("T1-C3B-HARC-F", engine.OUT / "T1-C3B-HARC-F_h5.parquet"), ("22", "FINAL"): ("T1-FULL-FINAL", engine.OUT / "T1-FULL-FINAL_h22.parquet")}


def sha_code(id: str, h: str) -> str:
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == id and r["h"] == h and r["team"] == "T1"]
    return rows[0]["code_sha"][:12] if rows else "—"


def sha_series(h: str, key: str) -> str:
    return hashlib.sha256(SER[(h, key)][1].read_bytes()).hexdigest()[:16]


def version_rows() -> list:
    """Строки по горизонтам: (h, версия, ключ ряда, метка, параметров, M17 без КЛ, цель, КЛ, M17 с КЛ, проверка без / с КЛ)."""
    u6, d6 = pd.read_csv(R / "T1/C5/u6_variants.csv").set_index("key"), json.loads((R / "T1/C5/u6_decision.json").read_text())
    u5, d5 = pd.read_csv(R / "T1/C4/u5_variants.csv").set_index("key"), json.loads((R / "T1/C4/u5_decision.json").read_text())
    fr = pd.read_csv(R / "T1/C5/full_ref.csv").iloc[0]
    k = pd.read_csv(KAL_FULL)
    kl22 = float(k[(k["model"] == "HARJ") & (k["h"] == 22) & (k["variant"] == "KL1")]["M17"].iloc[0])
    g1, g5, g22 = 0.480, 0.740, float(fr["target_M17"])
    rows = [("1", "точная", "FINAL", u6.loc["FINAL"], d6["kl"], g1, V_FULL, "нет"), ("1", "простая", "K6x0", u6.loc["K6x0"], d6["kl"], g1, "воспроизведено, замечание 3 (VERIFY_FULL)", "нет"),
            ("5", "точная", d5["precise"], u5.loc[d5["precise"]], "KL1", g5, "воспроизведено (VERIFY_R3_HG, dev)", V_SIMP), ("5", "простая", d5["simple"], u5.loc[d5["simple"]], "KL1", g5, "воспроизведено (VERIFY_R3_HG, dev)", V_SIMP),
            ("5", "HAR-J FINAL", "FINAL", u5.loc["FINAL"], "KL1", g5, V_FULL, V_KAL5), ("5", "K6x0", "K6x0", u5.loc["K6x0"], "KL1", g5, V_SIMP, V_SIMP)]
    out = []
    for h, lab, key, r, kl, goal, v0, v1 in rows:
        raw = r["M17_full_raw"]
        cal = r["M17_full_KL"] if "M17_full_KL" in r else r["M17_full_KL1"]
        out.append({"h": h, "версия": lab, "ряд": SER[(h, key)][0], "входов": int(r["params"]), "М17 без калибровки": c(raw), "цель": c(goal, 3), "достигнута": "да" if raw <= goal else "нет",
                    "КЛ (выбор на dev)": kl, "М17 с калибровкой": c(cal), "достигнута (с КЛ)": "да" if cal <= goal else "нет", "проверка (без / с КЛ)": f"{v0} / {v1}", "_key": key})
    out.append({"h": "22", "версия": "точная = простая", "ряд": "T1-FULL-FINAL", "входов": int(u5.loc["FINAL", "params"]), "М17 без калибровки": c(float(fr["M17_full"])), "цель": c(g22, 3),
                "достигнута": "да" if float(fr["M17_full"]) <= g22 else "нет", "КЛ (выбор на dev)": "KL0 (КЛ1 не принята на dev)", "М17 с калибровкой": c(float(fr["M17_full"])), "достигнута (с КЛ)": "нет",
                "проверка (без / с КЛ)": f"{V_FULL} / —", "_key": "FINAL"})
    out[-1]["_ceiling22"] = c(kl22)
    return out


def text() -> str:  # xtask: длинная — линейная сборка разделов из таблиц
    rows = version_rows()
    d5, d6 = json.loads((R / "T1/C4/u5_decision.json").read_text()), json.loads((R / "T1/C5/u6_decision.json").read_text())
    c4, c5 = json.loads((R / "T1/C4/decision.json").read_text()), json.loads((R / "T1/C5/decision.json").read_text())
    ceil22 = rows[-1].pop("_ceiling22")
    st5 = pd.read_csv(R / "T1/C5/dev_stage.csv")
    tab = {h: pd.DataFrame([{k: v for k, v in r.items() if k not in ("h", "_key")} for r in rows if r["h"] == h]) for h in ("1", "5", "22")}
    shas = pd.DataFrame([{"h": r["h"], "версия": r["версия"], "ряд": r["ряд"], "sha кода (12)": sha_code(r["ряд"], r["h"]), "sha ряда (16)": sha_series(r["h"], r["_key"])} for r in rows])
    o = ["# FIX_READY — HAR-J: готовность к заморозке (лист Р3-T1H2)", "",
         "Статус: сводка, не манифест. Числа — М17 full 2017–2025 (основная агрегация, Д7); цели — Ж-312 (`TARGET`); КЛ — выбор на dev (KAL, толкование (30)); «простая» — правило (10) (`U6_REPORT`, `U5_REPORT`). "
         "Все цифры full — исследовательские (потолок): подбор и счёт на одних данных, честная половина — dev.", "",
         "## h = 1", "", md(tab["1"]), "", f"**Рекомендованная:** {d6['recommended']} + {d6['kl']} — по (10): отношение простой к точной {c(d6['ratio'])} ≤ 1,02 (`T1/C5/U6_REPORT.md`).", "",
         "## h = 5", "", md(tab["5"]), "",
         f"**Рекомендованная (U5):** {d5['recommended']} + KL1: отношение {c(d5['ratio'])}. Оговорка VERIFY_R3_SIMP, замечание 3: если «точной» считать HAR-J FINAL + КЛ1 (толкование (30)), K6x0 + КЛ1 проходит правило (10) "
         "(М17 full 0,6337, отношение 0,9975, dev p 0,322) и есть простая версия с 20 параметрами и одним входным рядом; выбор «точной» — за дирижёром, числа те же.", "",
         "## h = 22", "", md(tab["22"]), "",
         "**Рекомендованная:** T1-FULL-FINAL + KL0 — точная и она же простая: проверенной простой версии для h = 22 нет (K6x0 и HAR-C на full не считались, HAR-C h22 — справочный горизонт, `C3B.md`); выбор калибровки по `KAL_OSN.csv` — KL0 (толкование (30)). "
         "Цель 0,900 не достигнута, циклы 2 из 2 израсходованы (толкование (36)); без нового разрешения не считаются.", "",
         f"Цикл 4 (`T1/C4/C4_DEV.md`): принята — {c4['selected'] or 'ни одна'}. Цикл 5 (`T1/C5/C5_DEV.md`): принята — {c5['selected'] or 'ни одна'}; лучшая Δ на dev {c(st5['delta'].max(), 2)} %. "
         f"Цель не достигнута; справочно (потолок) КЛ1 на full даёт М17 {ceil22}, но на dev не принята (`KAL.md`), в основную спецификацию не входит. Статус «таргет достигнут» (29) для h = 22 не присваивается.", "",
         "## Что нужно для заморозки (манифест пишет дирижёр после коммита)", "",
         "1. **Коммит.** Рабочее дерево листа: `models_v2/gl3v/t1c5/*`, `docs/otchety/gl3v/T1/C5/*`, `T1/FIX/*`, `data/regen/gl3v/T1/T1-C5-*`, `tests/test_gl3v_t1c5_*`, строки реестра цикла 5 (6 пар dev). Коммит делает дирижёр; sha коммита — в манифест.",
         "2. **sha кода и рядов** — таблица ниже (из реестра и файлов рядов, пересчитать при заморозке); калиброванные числа считаются `kal.pit.factor` из сырых рядов (sha `kal/pit.py`: " + hashlib.sha256(Path(pit.__file__).read_bytes()).hexdigest()[:12] + ").",
         "3. **Независимая проверка.** h1: FINAL — воспроизведено (VERIFY_FULL); K6x0 h1 — с замечанием 3; **калибровка h1 (КЛ1) независимо не проверена** — по (29) статус «таргет достигнут» для h1 с КЛ без проверки не присваивается (без КЛ цель h1 достигнута: 0,4204). "
         "h5: KL1 проверена; HAR-C — VERIFY_R3_HG (dev). Цикл 5 h22 и U6 независимо не проверялись.",
         "4. **Зависимости.** Калибровка — пакет `kal` (правится листом KAL2). K6x0 h1 зарегистрирован после full FINAL (VERIFY_FULL, замечание 3) — раскрыть.", "", md(shas)]
    return "\n".join(o) + "\n"


def check() -> list:
    bad = []
    if OUT.read_text() != text():
        bad.append("FIX_READY.md не совпадает с текстом из таблиц и рядов")
    for (h, k), (id, p) in SER.items():
        if not p.exists():
            bad.append(f"нет ряда {p.name}")
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--write"]:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text())
        return 0
    bad = check()
    print("\n".join(bad) if bad else "FIX_READY --check: ок")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
