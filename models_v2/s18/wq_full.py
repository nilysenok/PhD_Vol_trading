"""W6-Q, полная таблица сравнений, разложение, вклад 24.02.2022 и чувствительность (Ж-282; поручение координатора 15:25). Только чтение рядов W1–W6; пишет только
`docs/otchety/harj_struct/W6/Q/{FULL_TABLE.csv, DECOMP.csv, DAY_0224.csv, SENS.csv}`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение (исследовательское продолжение после просмотра P1/P2).
Одно определение статистик — функции оценщика (`a_eval_tab.losses`, `a_eval_tab._row`: Δ % от базы, интервал 90 % стационарного бутстрапа B = 10 000 / блок 20 / seed 0, p бутстрапа, DM NW односторонний),
`w1_eval_cfg.frame` (d, t_plus, rv = rck побитно), `w1_eval_cfg.real_controls` (K2 = XGBoost, K3 = LightGBM). Как `wp_full`.
- FULL_TABLE: W6-Q1 и W6-Q2 против W5-P1, W5-P1s, W5-P2, W4-O1a (A/K 50/50), W1-A, S-RCK, S-RCD, K2, K3. Строка семейства (`EVAL_STATS.csv`, kind = main, окно M) — p Холма N из EVAL_STATS,
  пересчёт сверяется со строкой семейства на точности файла (12 значащих цифр, иначе отказ); прочие — Бонферрони min(1, N·p_DM), N — ключ `S.W6.Q.registered`.
- DECOMP: Δ(X | S-RCK) = уровень Δ(K1d | S-RCK) + линейная форма Δ(L | S-RCK) − Δ(K1d | S-RCK) + квадраты Δ(X | S-RCK) − Δ(L | S-RCK), по суммам дневных потерь (тождество):
  X = W6-Q1, L = W6-Q1L; X = W5-P1, L = W3-K1a (справочно). У W6-Q2 и W5-P2 зарегистрированного пути без квадратов нет — только уровень + форма целиком (новых рядов на D_M не считаю).
- DAY_0224: вклад дня t⁺ = 2022-02-24 в Δ (п. п. и доля) и строка `_row` на 2197 датах без него — справочно, ничего под день не настраивается.
- SENS: концентрация (доля Δ от 22 лучших дней по разности потерь), Δ без 22 лучших дней; годы — `EVAL_YEARS.csv` оценщика.
Запуск: python3 -W ignore -m models_v2.s18.wq_full --write | --check (только чтение: пересчёт и сверка с файлами)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import datetime  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import a_eval_tab as AT  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402

ROOT = WKD.ROOT
H = ROOT / "data/regen/harj_struct"
DOCS = ROOT / "docs/otchety/harj_struct/W6/Q"
OUTS = {k: DOCS / ("%s.csv" % k) for k in ("FULL_TABLE", "DECOMP", "DAY_0224", "SENS")}
STATS = DOCS / "EVAL_STATS.csv"
SERIES = {"W6-Q1": H / "W6/Q/W6-Q1.parquet", "W6-Q2": H / "W6/Q/W6-Q2.parquet", "W6-Q1L": H / "W6/Q/W6-Q1L.parquet", "W6-Q1e": H / "W6/Q/W6-Q1e.parquet"}
SAVED = {"W5-P1": H / "W5/P/W5-P1.parquet", "W5-P1s": H / "W5/P/W5-P1s.parquet", "W5-P2": H / "W5/P/W5-P2.parquet", "W4-O1a": H / "W4/O/W4-O1a.parquet",
         "W1-A": H / "W1/A/W1-A1.parquet", "S-RCD": H / "RD/rcd.parquet", "W3-K1a": H / "W3/K/W3-K1a.parquet", "W3-K1d": H / "W3/K/W3-K1d.parquet"}
MAINS = ("W6-Q1", "W6-Q2")
BASES = ("W5-P1", "W5-P1s", "W5-P2", "W4-O1a", "W1-A", "S-RCK", "S-RCD", "K2", "K3")
NAMES = {"W4-O1a": "A/K 50/50", "K2": "XGBoost", "K3": "LightGBM"}
CODE = ("models_v2/s18/wq_full.py", "models_v2/s18/a_eval_tab.py", "models_v2/s18/a_eval_stat.py", "models_v2/s18/w1_eval_cfg.py")
KEY, DAY, TOP = "S.W6.Q.registered", np.datetime64("2022-02-24"), 22
COLS = ["series", "base", "base_name", "qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "p_adj", "adj", "family_hyp"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_sha() -> str:
    h = hashlib.sha256()
    for p in CODE:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def n_key() -> int:
    k = C.read_cp(REG.CKPT).get(KEY)
    if not isinstance(k, dict) or not isinstance(k.get("n"), int):
        raise SystemExit("нет ключа %s с n — отказ" % KEY)
    return k["n"]


def load() -> tuple:
    rk = pd.read_parquet(WFD.RCK)
    tp = pd.DatetimeIndex(rk["t_plus"])
    if C.dates_sha(rk["d"], tp) != (C.T_SHA, C.P_SHA):
        raise SystemExit("sha дат ≠ пакету — отказ")
    F = {k: C.frame(k, p, rk)["F"].to_numpy(float) for k, p in {**SERIES, **SAVED}.items()}
    F["S-RCK"] = rk["F"].to_numpy(float)
    rc = C.real_controls(rk)
    F["K2"], F["K3"] = np.asarray(rc["K2"], float), np.asarray(rc["K3"], float)
    return rk["rv"].to_numpy(float), tp, F, AT.losses(rk["rv"].to_numpy(float), F)


def full(tp, ls, N: int) -> pd.DataFrame:
    st = pd.read_csv(STATS, comment="#")
    fam = st[(st["kind"] == "main") & (st["window"] == "M")]
    allm, rows = np.ones(len(tp), bool), []
    for h in MAINS:
        for b in BASES:
            r = AT._row("full", "M", "", h, b, ls, tp, allm)
            f = fam[(fam["series"] == h) & (fam["base"] == b)]
            if len(f):
                f = f.iloc[0]
                bad = [k for k in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot") if float("%.12g" % float(r[k])) != float(f[k])]
                if bad:
                    raise SystemExit("%s против %s: пересчёт ≠ EVAL_STATS (%s) по %s — отказ" % (h, b, f["hypothesis"], bad))
                padj, adj, hyp = float(f["p_holm_N"]), "Холм N %d (строка семейства EVAL_STATS)" % int(f["n_holm"]), f["hypothesis"]
            else:
                padj, adj, hyp = min(1.0, N * float(r["p_dm"])), "Бонферрони min(1, %d·p) — верхняя граница, справочно" % N, ""
            rows.append(dict(series=h, base=b, base_name=NAMES.get(b, b), qlike_h=r["qlike_h"], qlike_b=r["qlike_b"], delta_pct=r["delta_pct"], lo90=r["lo90"], hi90=r["hi90"],
                             p_dm=r["p_dm"], p_boot=r["p_boot"], p_adj=padj, adj=adj, family_hyp=hyp))
    n_fam = sum(bool(r["family_hyp"]) for r in rows)
    if n_fam != len(fam[fam["series"].isin(list(MAINS)) & fam["base"].isin(list(BASES))]):
        raise SystemExit("не все строки семейства с базами таблицы сверены — отказ")
    return pd.DataFrame(rows, columns=COLS)


def decomp(ls) -> pd.DataFrame:
    q0 = float(ls["S-RCK"].mean())
    d = {k: 100.0 * (float(ls[k].mean()) - q0) / q0 for k in ls}
    rows = []
    for x, lin in (("W6-Q1", "W6-Q1L"), ("W5-P1", "W3-K1a"), ("W6-Q2", None), ("W5-P2", None)):
        lev = d["W3-K1d"]
        parts = [("уровень (W3-K1d)", lev)]
        if lin:
            parts += [("линейная форма (%s − W3-K1d)" % lin, d[lin] - lev), ("квадраты (%s − %s)" % (x, lin), d[x] - d[lin])]
        else:
            parts += [("форма целиком (%s − W3-K1d; пути без квадратов не зарегистрировано)" % x, d[x] - lev)]
        tot = sum(v for _, v in parts)
        if abs(tot - d[x]) > 1e-9:
            raise SystemExit("разложение %s: сумма частей ≠ Δ — отказ" % x)
        rows += [dict(series=x, part=p, delta_pct_vs_S_RCK=v, total=d[x]) for p, v in parts]
    return pd.DataFrame(rows)


def day(tp, ls) -> pd.DataFrame:
    i = np.where(tp.to_numpy("datetime64[D]") == DAY)[0]
    if len(i) != 1:
        raise SystemExit("дата t⁺ 2022-02-24 не найдена однозначно — отказ")
    m = np.ones(len(tp), bool)
    m[i[0]] = False
    rows = []
    for h in ("W6-Q1", "W6-Q2", "W6-Q1L", "W6-Q1e"):
        for b in BASES:
            if h not in MAINS and b != "S-RCK":
                continue
            r = AT._row("day", "M-0224", "", h, b, ls, tp, m)
            n, qb = len(tp), float(ls[b].mean())
            c = 100.0 * (float(ls[h][i[0]]) - float(ls[b][i[0]])) / n / qb
            dfull = 100.0 * (float(ls[h].mean()) - qb) / qb
            rows.append(dict(series=h, base=b, delta_full_pct=dfull, day_contrib_pp=c, day_share=c / dfull if dfull else np.nan, n_wo=r["n"], delta_wo_pct=r["delta_pct"],
                             lo90_wo=r["lo90"], hi90_wo=r["hi90"], p_dm_wo=r["p_dm"], p_boot_wo=r["p_boot"]))
    return pd.DataFrame(rows)


def sens(ls) -> pd.DataFrame:
    rows = []
    for h in ("W6-Q1", "W6-Q2", "W6-Q1L", "W6-Q1e", "W5-P1", "W5-P2"):
        for b in ("S-RCK", "K2", "K3", "W5-P1", "W5-P2"):
            if h == b:
                continue
            dd = ls[h] - ls[b]
            qb = float(ls[b].mean())
            top = np.argsort(dd)[:TOP]
            keep = np.ones(len(dd), bool)
            keep[top] = False
            dfull = 100.0 * float(dd.mean()) / qb
            ctop = 100.0 * float(dd[top].sum()) / len(dd) / qb
            rows.append(dict(series=h, base=b, delta_full_pct=dfull, top22_contrib_pp=ctop, top22_share=ctop / dfull if dfull else np.nan,
                             delta_wo_top22_pct=100.0 * (float(ls[h][keep].mean()) - float(ls[b][keep].mean())) / float(ls[b][keep].mean())))
    return pd.DataFrame(rows)


def _header(kind: str) -> str:
    ins = {str(p.relative_to(ROOT)): _sha(p) for p in list(SERIES.values()) + list(SAVED.values()) + [WFD.RCK, STATS]}
    return ("# wq-full-1 · %s · DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение\n"
            "# записано %s по часам машины; код sha256 %s (%s)\n# входы sha256: %s; K2, K3 — `w1_eval_cfg.real_controls`\n"
            % (kind, datetime.datetime.now().isoformat(timespec="seconds"), code_sha(), ", ".join(CODE), "; ".join("%s=%s" % kv for kv in ins.items())))


def _body(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.12g")


def _file_body(p) -> str:
    return "".join(ln for ln in p.read_text(encoding="utf-8").splitlines(keepends=True) if not ln.startswith("#"))


def _write(out, text: str) -> None:
    """Атомарная запись только в OUTS; существующий файл — отказ."""
    if out not in OUTS.values():
        raise SystemExit("запись разрешена только в %s" % ", ".join(p.name for p in OUTS.values()))
    if out.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % out.name)
    out.with_name(out.stem + ".tmp.csv").write_text(text, encoding="utf-8")
    out.with_name(out.stem + ".tmp.csv").replace(out)
    print("записан %s" % out.name)


def main(argv) -> int:
    if "--write" not in argv and "--check" not in argv:
        print(__doc__)
        return 2
    rv, tp, F, ls = load()
    out = {"FULL_TABLE": full(tp, ls, n_key()), "DECOMP": decomp(ls), "DAY_0224": day(tp, ls), "SENS": sens(ls)}
    print("full: строк %d, из них семейства (сверены с EVAL_STATS, 12 значащих цифр) %d" % (len(out["FULL_TABLE"]), int((out["FULL_TABLE"]["family_hyp"] != "").sum())))
    if "--check" in argv:
        bad = [k for k, df in out.items() if not OUTS[k].exists() or _file_body(OUTS[k]) != _body(df)]
        print("check: %s" % ("ok — файлы совпадают с пересчётом" if not bad else "FAIL: " + ", ".join(bad)))
        return 1 if bad else 0
    if any(p.exists() for p in OUTS.values()):
        raise SystemExit("выходы уже есть — повторная запись отказана")
    kinds = {"FULL_TABLE": "полная таблица сравнений", "DECOMP": "разложение уровень / линейная форма / квадраты", "DAY_0224": "вклад 24.02.2022 (справочно)", "SENS": "концентрация, без 22 лучших дней"}
    for k, df in out.items():
        _write(OUTS[k], _header(kinds[k]) + _body(df))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
