"""NI_FIX.csv — не меньшая эффективность пар «точная — простая» из `FIX_h*.json` на dev (толкование (42), STAT_CARD §5). CLI: `--write` | `--check`.

Только сохранённые ряды (КЛ каждой версии — её собственная, (37)); окно dev — строгий t⁺ ≤ 31.12.2021; бутстрап B = 2000, seed 2811.
"""
from __future__ import annotations

import sys

from . import boot, core
from . import series as S
from .csvio import run, to_text

OUT = S.STAT / "NI_FIX.csv"
# (h, модель, точная (id ряда, КЛ), простая (id ряда, КЛ)); пара объявлена в карточке до счёта
PAIRS = [(1, "HAR-J", ("T1-FULL-FINAL", "KL1"), ("T1S4.h1.R1", "KL1")),  # Р5-FIXR6, (101), (107): простая HAR-J — со скачками; HAR-RV — строки «контроль» ниже (прежние пары, их читают закрытые отчёты T1)
         (5, "HAR-C (точная) против K6x0", ("T1-C3B-HARC-F", "KL1"), ("T1-U5-K6x0", "KL1")),
         (5, "HAR-J FINAL (точная) против Cjfe", ("T1-FULL-FINAL", "KL1"), ("T1S4.h5.Cjfe", "KL1")),
         (1, "HAR-RV (контроль, не замена (101)): FINAL против K6x0", ("T1-FULL-FINAL", "KL1"), ("T1U.K6x0", "KL1")),
         (5, "HAR-RV (контроль, не замена (101)): FINAL против K6x0", ("T1-FULL-FINAL", "KL1"), ("T1-U5-K6x0", "KL1")),
         (1, "XGBoost", ("T2-FULL", "KL2"), ("T2H.Kv", "KL1")),
         (5, "XGBoost", ("T2-FULL.r2", "KL4"), ("T2U.Kv.r2", "KL1")),
         (22, "XGBoost", ("T2-FULL", "KL0"), ("T2U.Kv", "KL0")),
         (5, "LightGBM", ("T3-FULL", "KL4"), ("T3c5.U5", "KL1")),
         # Р5-FIXV: пары версий S2 (толкования (91), (92)); против базы S2 — авторские решения `T*/S2`, здесь — против версии манифеста: R1 против S1 даёт рекомендацию h1
         (1, "HAR-RV (контроль, не замена (101)): S1 → R1", ("T1S.S1", "KL1"), ("T1S2.R1", "KL1")),
         (5, "XGBoost: Kv.r2 → D1", ("T2U.Kv.r2", "KL1"), ("T2S2.D1", "KL1")),
         (22, "XGBoost: Kv → K3", ("T2U.Kv", "KL0"), ("T2S2.K3", "KL0")),
         (5, "LightGBM: L4 → R2", ("US.L4", "KL1"), ("T3S2.R2", "KL1"))]
NO_PAIR = [(22, "HAR-J", "точная ≡ простая ≡ рекомендованная (T1c10.J1b, КЛ0, (125) Б1); прежняя точная T1-FULL-FINAL — отдельная строка манифеста, решение (42) по ней — T1/C10"),
           (5, "HAR-C", "точная ≡ простая (T1-C3B-HARC-F, КЛ1, 20 входов): пара совпадает с самой собой"),
           (1, "LightGBM", "простой версии нет: в манифесте точная T3c5.F2f и прежняя точная T3-FULL"),
           (22, "LightGBM", "версия одна (T3c3.F3)")]
COLS = ["h", "model", "exact_id", "exact_kl", "exact_inputs", "simple_id", "simple_kl", "simple_inputs", "n_rows", "m17_exact", "m17_simple", "loss_pct",
        "upper90_pct", "cond_a", "cond_b", "accepted", "B", "seed", "m17_dev_fix_exact", "m17_dev_fix_simple", "base_id", "base_kl", "base_role", "verdict"]


def most_accurate(h: int, model: str) -> dict:
    """Наиболее точная версия модели и горизонта по М17 dev среди версий манифеста (толкование (59)); HAR-C — отдельная модель; без числа dev версия не участвует."""
    got = [v for v in S.fix_versions(h) if v["model"] == model and v["numbers"].get("m17_dev") is not None]
    return min(got, key=lambda v: v["numbers"]["m17_dev"])


def exact_version(h: int, model: str) -> dict:
    """Версия с ролью «точная» манифеста FIX (Р5-FIXV, (98)); у HAR-C — своя модель. Наиболее точная по dev (59), если у неё роль «точная»; иначе (точная прежняя, (92) п. 3) — версия с этой ролью."""
    b = most_accurate(h, model)
    got = [v for v in S.fix_versions(h) if v["model"] == model and v["role"] == "exact"]
    return b if b["role"] == "exact" or not got else got[0]


def base_role(h: int, ve: dict, vs: dict) -> tuple:
    """(id, КЛ, роль строки) базы по (59): строка пары — основная, если база в паре точная; «справочно», если наиболее точная — простая или версия вне пары."""
    b = most_accurate(h, ve["model"])
    key = (b["series_id"], b["kl"])
    if key == (ve["series_id"], ve["kl"]):
        return *key, "точная = наиболее точная (59)"
    if key == (vs["series_id"], vs["kl"]):
        return *key, "справочно: исходная полная; наиболее точная — простая версия (59)"
    return *key, f"справочно: пара не содержит наиболее точную {b['series_id']} + {b['kl']} (59); решение (42) по ней — T1/S, U/S, T1–T3/S2"


def pair_row(h: int, model: str, e: tuple, s: tuple) -> dict:
    ve, vs = S.find_version(h, *e), S.find_version(h, *s)
    fe, fs = S.version_frames(ve, "dev"), S.version_frames(vs, "dev")
    L = core.pair_losses(fs, fe, h, "dev")
    core.require_years(L, "dev")
    r = boot.ni_upper([], [], h, "dev", boot.B_NI, L=L)
    verdict = "принята простая (а и б)" if r["accepted"] else "остаётся точная: " + ", ".join(
        t for t, ok in (("(а) потеря > 0,5 %", r["cond_a"]), ("(б) верхняя граница > 1,0 %", r["cond_b"])) if not ok)
    bid, bkl, brole = base_role(h, ve, vs)
    return {"h": h, "model": model, "base_id": bid, "base_kl": bkl, "base_role": brole, "exact_id": e[0], "exact_kl": e[1], "exact_inputs": ve.get("n_inputs"), "simple_id": s[0], "simple_kl": s[1],
            "simple_inputs": vs.get("n_inputs"), "n_rows": len(L), "m17_exact": r["m17_exact"], "m17_simple": r["m17_simple"], "loss_pct": r["loss_pct"],
            "upper90_pct": r["upper90_pct"], "cond_a": r["cond_a"], "cond_b": r["cond_b"], "accepted": r["accepted"], "B": r["B"], "seed": boot.SEED,
            "m17_dev_fix_exact": ve["numbers"].get("m17_dev"), "m17_dev_fix_simple": vs["numbers"].get("m17_dev"), "verdict": verdict}


def build() -> str:
    rows = [pair_row(*p) for p in PAIRS]
    rows += [{"h": h, "model": m, "verdict": "пары нет: " + why} for h, m, why in NO_PAIR]
    return to_text(sorted(rows, key=lambda r: (r["model"].split()[0], r["h"])), COLS)


def main(argv: list) -> int:
    return run(argv, OUT, build, "ni_fix", snap=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
