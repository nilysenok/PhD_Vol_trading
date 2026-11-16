"""W4-O (Ж-279 п. 5; карточка `docs/otchety/harj_struct/W4/O/CARD.md`, разд. 6): сводная диагностика дополнительности A и K по сохранённым рядам — ТОЛЬКО после регистрации.
Статус: DEVELOPMENT / HISTORICAL; гипотеза предложена после просмотра W1–W3 — исследовательское продолжение, не независимое подтверждение. Описание, не критерий.
Все 2198 дат, обычная QLIKE ℓ = Y/F − ln(Y/F) − 1 (`wo_model.qlike`); Δ_K = ℓ(Y, K) − ℓ(Y, A) (минус — K лучше), шкала — % QLIKE A (Σ ℓ_A).
Строки (`DIAG_COMPL.csv`, `"v"` = `wo-diag-1` в шапке):
- `diff`: различие прогнозов — доля дат h ≠ 0, квантили h 5/25/50/75/95 %, среднее |h|, corr(ln A, ln K) (корреляция уровней — не довод об отсутствии дополнительной информации);
- `wins`: дни выигрыша K у A / A у K / равенство — число, доля, Σ Δ_K в % QLIKE A, средний размер выигрыша и проигрыша; квантили Δ_K;
- `vs_srck`: совпадение дней выигрыша у общей базы S-RCK: клетки (A лучше S-RCK?, K лучше S-RCK?) — число дней и Σ выигрыша каждого канала в % QLIKE S-RCK;
- `mix50`: QLIKE зарегистрированной смеси √(A·K) (= W4-O1a), Δ к A и к K в %, тождество п. 5 по дням (max отн. ошибка ≤ 1e-12, иначе отказ).
Оракул «лучший канал дня» не считается и не печатается (п. 5). 22 лучших дня из диагностики не удаляются.
Запуск (после «зарегистрировано»): python3 -W ignore -m models_v2.s18.wo_diag --write; `--check` — пересчёт и сверка с файлом, без записи."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import wo_data as OD
from models_v2.s18 import wo_model as OM
from models_v2.s18 import wo_walk as WW

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/otchety/harj_struct/W4/O/DIAG_COMPL.csv"
HEAD = "# v=wo-diag-1; DEVELOPMENT / HISTORICAL; W4-O, Ж-279 п. 5; 2198 дат D_M; описание, не критерий; гипотеза после просмотра W1–W3"


def table(fa, fk, f0, y) -> pd.DataFrame:
    h = np.log(fk) - np.log(fa)
    la, lk, l0, lm = OM.qlike(y, fa), OM.qlike(y, fk), OM.qlike(y, f0), OM.qlike(y, np.sqrt(fa * fk))
    gap = 0.5 * (la + lk) - lm
    e = float(np.max(np.abs(gap - OM.geo_gap(y, fa, fk)) / np.maximum(1.0, np.abs(gap))))
    if not e <= 1e-12:
        raise SystemExit("тождество п. 5 по дням нарушено (%.2e) — отказ" % e)
    dk, SA, S0 = lk - la, la.sum(), l0.sum()
    rows = [("diff", "share_h_nonzero", float(np.mean(h != 0)))]
    rows += [("diff", "h_q%02d" % q, float(np.quantile(h, q / 100))) for q in (5, 25, 50, 75, 95)]
    rows += [("diff", "mean_abs_h", float(np.mean(np.abs(h)))), ("diff", "corr_lnA_lnK", float(np.corrcoef(np.log(fa), np.log(fk))[0, 1]))]
    for nm, m in (("K_wins", dk < 0), ("A_wins", dk > 0), ("tie", dk == 0)):
        rows += [("wins", nm + "_n", int(m.sum())), ("wins", nm + "_share", float(m.mean())), ("wins", nm + "_sum_pct_A", float(100 * dk[m].sum() / SA)),
                 ("wins", nm + "_mean_size", float(dk[m].mean()) if m.any() else np.nan)]
    rows += [("wins", "dK_q%02d" % q, float(np.quantile(dk, q / 100))) for q in (1, 5, 25, 50, 75, 95, 99)]
    ga, gk = l0 - la, l0 - lk
    for a_ in (True, False):
        for k_ in (True, False):
            m = ((ga > 0) == a_) & ((gk > 0) == k_)
            tag = "A%s_K%s" % ("+" if a_ else "-", "+" if k_ else "-")
            rows += [("vs_srck", tag + "_n", int(m.sum())), ("vs_srck", tag + "_gainA_pct", float(100 * ga[m].sum() / S0)), ("vs_srck", tag + "_gainK_pct", float(100 * gk[m].sum() / S0))]
    rows += [("mix50", "qlike_mix", float(lm.mean())), ("mix50", "d_vs_A_pct", float(100 * (lm.mean() / la.mean() - 1))), ("mix50", "d_vs_K_pct", float(100 * (lm.mean() / lk.mean() - 1))),
             ("mix50", "mean_geo_gap", float(OM.geo_gap(y, fa, fk).mean())), ("mix50", "identity_maxerr", e)]
    return pd.DataFrame(rows, columns=["block", "name", "value"])


def compute() -> pd.DataFrame:
    inp = OD.load()
    rv = WW.load_rv()          # отказ до регистрации всех строк W4-O*
    from models_v2.s18 import wf_data as WFD
    f0 = pd.read_parquet(WFD.RCK, columns=["F"])["F"].to_numpy(float)
    return table(inp["fa"], inp["fk"], f0, rv)


def main(argv) -> int:
    if "--write" in argv:
        if DOC.exists():
            raise SystemExit("%s уже есть — перезапись отказана" % DOC.name)
        t = compute()
        tmp = DOC.with_suffix(".tmp")
        tmp.write_text(HEAD + "\n" + t.to_csv(index=False), encoding="utf-8")
        tmp.replace(DOC)
        print("записано %d строк в %s" % (len(t), DOC.name))
        return 0
    if "--check" in argv:
        t = compute()
        old = pd.read_csv(DOC, comment="#")
        ok = len(old) == len(t) and (old["name"] == t["name"]).all() and np.allclose(old["value"].astype(float), t["value"].astype(float), rtol=0, atol=1e-12, equal_nan=True)
        print("wo_diag --check: %s" % ("ok" if ok else "FAIL — файл ≠ пересчёту"))
        return 0 if ok else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
