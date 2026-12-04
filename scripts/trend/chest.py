#!/usr/bin/env python3
"""Л12 (Т-003): честный отбор параметров A (S3, S4, daily) — движок вариантов.

  --run sverka                 три прогона для сверки движка с a_sprav (baza; R-040-zap = do_goda_Y; R-005-zap = do_goda_Y_kom_005)
  --run <имя|krugN>            вариант карточки (CHEST_KARTOCHKA.md) или все варианты круга N (круги — `chest_lib.circles()`), ещё не записанные в реестр
                               (№ 49 META и № 51 OBSH собираются из готовых выходов, chest_k4.py; псевдо-годы 2019–2021 — в chest/krug4/pseudo/; № 79 KOMB-3 — chest_k6.py)
  --itog                       счёт итога по лучшему из всех попыток реестра (CHEST_ITOG.md): csv в chest/itog/ (устойчивость, бутстрап, DSR, честная половина,
                               таблица «экспозиция и ставка» — база, R-040, лучший); если лучший не сменился — только DSR, честная половина и таблица экспозиции
                               (остальное — прежние csv, sha позиций сверен)
  --ogov                       Л18: csv оговорок итога (зависимость от одного дня, лаг исполнения, точка отсчёта, таблица «экспозиция и ставка» в % годовых) из выходов вариантов
                               и цен (date <= 2026-02-27); варианты не считаются, реестр не меняется; тот же счёт делает --itog
  --razbor                     счёт разбора (CHEST_RAZBOR.md): csv в chest/razbor/
  --krug2                      счёт блока «потолок и контроль» круга 2: csv в chest/krug2/ (DSR, честная половина, устойчивость к подпериодам)
  --krug3                      счёт диагностики круга 3 (замечание проверяющего): csv в chest/krug3/ (процентили лучших по обучению, оракул, 75-й процентиль)
  --report                     пишет CHEST_RAZBOR.md, CHEST_KRUG1.md … CHEST_KRUG4.md, CHEST_KRUG5.md … CHEST_KRUG7.md (круги ≥ 5 — `chest_krug.py`; у ещё не посчитанного круга —
                               заголовок и «толкования» до счёта) и CHEST_ITOG.md из csv и реестра
  --check                      ничего не пишет: sha выходов против манифестов, реестр и документы против пересборки, сверка с a_sprav
Не более 2 процессов счёта. moex_volatility/** не правится; данные позже 2026-02-27 не читаются.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import a_sprav as ASM  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402

SVERKA = CL.OUT / "sverka.json"
REF = {"baza": "baza", "R-040-zap": "do_goda_Y", "R-005-zap": "do_goda_Y_kom_005"}
ITOG = {"R-040-zap": "do_goda_Y", "R-005-zap": "do_goda_Y_kom_005"}       # строки б, г A_ITOG.md


def _sprav_equal(name, pos, params_df, tickers=None):
    """Побитное равенство позиций и params.csv с a_sprav/<вариант> (по бумагам, если заданы)."""
    old = pd.read_parquet(AS.OUT / REF[name] / "daily_positions.parquet")
    op = pd.read_csv(AS.OUT / REF[name] / "params.csv", float_precision="round_trip")
    if tickers:
        old, op = old[old["ticker"].isin(tickers)], op[op["ticker"].isin(tickers)]
    ok, info = ASM.exact_equal(pos, old.reset_index(drop=True))
    op = op.sort_values(["strategy", "ticker", "test_year", "rank"]).reset_index(drop=True)
    p_ok = bool(params_df.reindex(columns=op.columns).equals(op))
    return ok, info, p_ok


def cmd_sverka(workers):
    res, t0 = {}, time.time()
    for cfg in [CL.baza_code()] + CL.zaplata():
        g = CR.run_group([cfg], workers)[cfg.name]
        pos, params, secs, wall, diag = g
        ok, info, p_ok = _sprav_equal(cfg.name, pos, CR.params_frame(cfg, params))
        print(f"{cfg.name}: позиции == a_sprav/{REF[cfg.name]} побитно: {ok}; params: {p_ok}; wall {wall} с", flush=True)
        res[cfg.name] = {"ref": REF[cfg.name], "positions_bitwise": ok, "params_equal": p_ok, "info": info, "wall_sec": wall}
        if not (ok and p_ok):
            raise SystemExit(f"СТОП: {cfg.name} не равен a_sprav/{REF[cfg.name]}")
        CR.write_out(cfg, pos, params, secs, wall, workers, diag)
        if cfg.num:
            row = CL.reestr_row(cfg, CL.read_pos(CL.OUT / cfg.name / CR.OUTS[0]), wall)
            _itog_equal(cfg.name, row, res[cfg.name])
            CL.append_reestr(row)
    res["all_equal"] = all(v["positions_bitwise"] and v["params_equal"] for v in res.values() if isinstance(v, dict))
    SVERKA.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("сверка:", res["all_equal"], f"({round(time.time() - t0)} с)")
    return 0


def _itog_equal(name, row, rec):
    """Строки вариантов 1, 2 «как в заплате» равны строкам б, г A_ITOG.md (sprav_stroki.csv)."""
    sp = pd.read_csv(CL.ROOT / "docs/plany/trend/a_itog/sprav_stroki.csv")
    sp = sp[sp["name"] == ITOG[name]].set_index("strategy")
    diffs = {}
    for s in CL.STRATS:
        for k, c in (("sharpe", "sharpe_all_ew"), ("ret", "ret"), ("expo", "expo"), ("tpy", "tpy"), ("dd", "dd"), ("wr", "wr")):
            diffs[f"{s}_{k}"] = abs(float(row[f"{s}_{k}"]) - float(sp.loc[s, c]))
    rec["a_itog_max_abs_diff"] = max(diffs.values())
    rec["a_itog_equal"] = bool(max(diffs.values()) < 1e-6)
    print(f"{name}: строки A_ITOG ({ITOG[name]}) совпали: {rec['a_itog_equal']} (макс. расхождение {rec['a_itog_max_abs_diff']:.2e})")
    if not rec["a_itog_equal"]:
        raise SystemExit(f"СТОП: {name} не равен строкам A_ITOG.md")


def sverka_ok():
    return SVERKA.exists() and json.loads(SVERKA.read_text()).get("all_equal") is True


def cmd_run(target, workers, tickers=None):
    if target == "sverka":
        return cmd_sverka(workers)
    if not sverka_ok():
        raise SystemExit("нет успешной сверки движка (chest/sverka.json): без неё варианты не считаются; сначала --run sverka")
    allc = CL.all_cfgs()
    circles = {f"krug{n}": f for n, f in CL.circles().items()}
    names = [c.name for c in circles[target]()] if target in circles else [target]
    if any(n not in allc for n in names):
        raise SystemExit(f"неизвестный вариант {target}; есть: {list(allc)}")
    done = set(CL.read_reestr()["name"])
    todo = [allc[n] for n in names if n not in done]
    groups = {}
    for c in (x for x in todo if not x.derived):
        groups.setdefault(c.sel_key(), []).append(c)
    pool = CR.make_pool(workers)
    try:
        for cfgs in groups.values():
            t0 = time.time()
            out = CR.run_group(cfgs, workers, tickers, pool)
            for c in cfgs:
                pos, params, secs, wall, diag = out[c.name]
                print(f"{c.num:>2} {c.name}: wall {wall} с, строк {len(pos)}", flush=True)
                if tickers:
                    continue
                CR.write_out(c, pos, params, secs, wall, workers, diag)
                CL.append_reestr(CL.reestr_row(c, CL.read_pos(CL.OUT / c.name / CR.OUTS[0]), wall))
                print(f"   мера {CL.read_reestr().iloc[-1]['mera_pct']:.1f} %", flush=True)
    finally:
        pool.close()
        pool.join()
    if not tickers:
        _derived(todo, workers)
    return 0


def _derived(todo, workers):
    """№ 49 (META) и № 51 (OBSH) — из готовых выходов (chest_k4); после остальных вариантов круга."""
    import chest_k4 as K4
    for c in (x for x in todo if x.derived):
        wall = K4.run_derived(c, workers)
        CL.append_reestr(CL.reestr_row(c, CL.read_pos(CL.OUT / c.name / CR.OUTS[0]), wall))
        r = CL.read_reestr().iloc[-1]
        print(f"{c.num:>2} {c.name}: wall {wall} с; мера {r['mera_pct']:.1f} %", flush=True)


def cmd_itog(workers):
    import chest_itog as IT
    return IT.run(workers)


def cmd_check():
    import chest_check as CK
    bad = CK.check()
    print("OK" if not bad else "FAIL\n" + "\n".join(bad))
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--razbor", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--krug2", action="store_true")
    ap.add_argument("--krug3", action="store_true")
    ap.add_argument("--itog", action="store_true")
    ap.add_argument("--ogov", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tickers")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.check:
        return cmd_check()
    if a.run:
        return cmd_run(a.run, a.workers, a.tickers.split(",") if a.tickers else None)
    if a.razbor:
        import chest_razbor as RZ
        return RZ.run(a.workers)
    if a.krug2:
        import chest_k2 as K2
        return K2.run()
    if a.krug3:
        import chest_k3 as K3
        return K3.run(a.workers)
    if a.itog:
        return cmd_itog(a.workers)
    if a.ogov:
        import chest_itog as IT
        import chest_ogov as OG
        OG.write(IT.best_of(IT.trials_frame())["name"])
        return 0
    if a.report:
        import chest_doc as CD
        return CD.write_all()
    ap.error("нужен --run, --razbor, --krug2, --krug3, --itog, --ogov, --report или --check")


if __name__ == "__main__":
    sys.exit(main() or 0)
