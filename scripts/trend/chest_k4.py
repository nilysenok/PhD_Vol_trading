"""Л15 (Т-003, круг 4): варианты, собираемые из готовых выходов, — META-040 (№ 49) и OBSH-040 (№ 51); псевдовневыборочные годы 2019–2021 для META.
Новых отборов здесь нет: пять правил META (R-040, O3-040, OB-040, UZ-040, VSE-SR) на 2019–2021 считает тот же движок (`chest_run.run_group`, годы Y = 2019…2021,
параметры года Y — только по барам < 1 января Y); на 2022–2025 берутся уже посчитанные выходы, sha сверяются с манифестами. Данные позже 27.02.2026 не читаются.
Текст CHEST_KRUG4.md — chest_doc4.py из реестра и csv chest/krug4/.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402

PSEUDO = (2019, 2020, 2021)
DIR = CL.OUT / "krug4"
PS_DIR = DIR / "pseudo"
META_CSV = DIR / "meta_past.csv"
RULES = CL.META_RULES
COMM_PAST = 0.0005                                         # комиссия оценки правил на прошлом — как комиссия оценки (карточка: 0,05 %)
RAW = {v: k for k, v in AI.L.V4NAME.items()}               # S3 → S3_Donchian
KEYS = ["date", "strategy", "ticker"]


def read_rows(path):
    """Строки daily_positions целиком (все столбцы), обрезка date <= 2025-12-31 (и CUTOFF) при чтении."""
    return pd.read_parquet(path, filters=[("date", "<=", min(AI.END1, AI.L.CUTOFF))])


def verify_sha(d):
    """sha выходов каталога против manifest.json; несовпадение — остановка (варианты не пересчитываются и не меняются)."""
    man = json.loads((Path(d) / "manifest.json").read_text())
    for fn, h in man["sha256"].items():
        if CR.sha(Path(d) / fn) != h:
            raise SystemExit(f"sha {Path(d).name}/{fn} не совпал с манифестом")
    return man


def pseudo_cfg(name):
    """Конфигурация правила для псевдовневыборочных годов: те же настройки, годы отбора 2019–2021, номера нет."""
    return replace(CL.all_cfgs()[name], num=0, years=PSEUDO)


def run_pseudo(workers):
    """Считает правила META на 2019–2021 (то, чего ещё нет в chest/krug4/pseudo/). Возвращает сумму wall-секунд посчитанного сейчас."""
    todo = [n for n in RULES if not (PS_DIR / n / "manifest.json").exists()]
    if not todo:
        return 0.0
    pool, tot = CR.make_pool(workers), 0.0
    try:
        for n in todo:
            cfg = pseudo_cfg(n)
            pos, params, secs, wall, diag = CR.run_group([cfg], workers, None, pool)[n]
            CR.write_out(cfg, pos, params, secs, wall, workers, diag, out=PS_DIR)
            tot += wall
            print(f"псевдо-годы {PSEUDO[0]}–{PSEUDO[-1]}: {n} wall {wall} с, строк {len(pos)}", flush=True)
    finally:
        pool.close()
        pool.join()
    return tot


def rule_positions(name):
    """Позиции правила за 2019–2025: псевдо-годы 2019–2021 + основной выход (2022–2025); sha обоих каталогов сверены."""
    verify_sha(PS_DIR / name)
    verify_sha(CL.OUT / name)
    a, b = CL.read_pos(PS_DIR / name / CR.OUTS[0]), CL.read_pos(CL.OUT / name / CR.OUTS[0])
    return pd.concat([a, b]).sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)


def sharpe_net(net):
    """Торговый Шарп ряда net: среднее · √252 / std (ddof = 1); std < 1e-12 → 0 (как calc_sharpe_v4)."""
    x = np.asarray(net, float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return 0.0 if sd < 1e-12 else float(x.mean() * sqrt(252) / sd)


def past_sharpe(pos, s, Y, first=PSEUDO[0]):
    """Шарп портфеля с равными весами по 17 бумагам (net после комиссии 0,05 %, день без бара — ноль, как в `ew_net`) на годах first … Y−1 стратегии s.
    Берутся только строки с датой < 1 января Y: год Y и позже в оценку правила не входят."""
    p = pos[(pos["date"] >= pd.Timestamp(year=first, month=1, day=1)) & (pos["date"] < pd.Timestamp(year=Y, month=1, day=1))]
    net = AI.ew_net(p, s, COMM_PAST)
    return sharpe_net(net.to_numpy()), len(net)


def past_table(poss, years=CL.YEARS):
    """Таблица выбора: для каждого (стратегия, год Y) — Шарп каждого из пяти правил на 2019 … Y−1; выбрано — наибольший (при равенстве — раньше в списке правил)."""
    rows = []
    for s in CL.STRATS:
        for Y in years:
            sh = {n: past_sharpe(poss[n], s, Y) for n in poss}
            pick = max(poss, key=lambda n: (sh[n][0], -list(poss).index(n)))
            rows += [{"strategy": s, "test_year": Y, "rule": n, "sharpe_past": sh[n][0], "n_days": sh[n][1], "chosen": int(n == pick)} for n in poss]
    return pd.DataFrame(rows)


def choice_of(table):
    """{(стратегия, год Y): выбранное правило} из таблицы выбора (ровно одно правило на пару)."""
    c = table[table["chosen"] == 1]
    if c.groupby(["strategy", "test_year"]).size().ne(1).any():
        raise ValueError("в таблице выбора должно быть ровно одно правило на (стратегия, год)")
    return {(r.strategy, int(r.test_year)): r.rule for r in c.itertuples()}


def assemble_meta(choice, frames):
    """Позиции META: для (стратегия, год Y) — строки выбранного правила за год Y (frames {правило: строки daily_positions}). Смена правила платит комиссию
    через Δпозиции на стыке лет (комиссия считается по склеенному ряду бумаги)."""
    parts = []
    for (s, Y), n in sorted(choice.items()):
        f = frames[n]
        parts.append(f[(f["strategy"] == RAW[s]) & (f["test_year"] == Y)])
    return pd.concat(parts).sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)


def assemble_blend(a, b, w=0.5):
    """Позиция = w·позиция(a) + (1−w)·позиция(b) по (дата, стратегия, бумага); дневная доходность до комиссии линейна по позиции, поэтому смешивается так же.
    Наборы ключей a и b должны совпадать (иначе ошибка, а не молчаливое объединение)."""
    m = a.merge(b, on=KEYS, how="outer", suffixes=("_a", "_b"), indicator=True)
    if (m["_merge"] != "both").any():
        raise ValueError(f"наборы строк не совпали: {m['_merge'].value_counts().to_dict()}")
    out = m[KEYS].copy()
    out["tf"], out["approach"], out["test_year"] = m["tf_a"], m["approach_a"], m["test_year_a"]
    out["position"] = w * m["position_a"] + (1 - w) * m["position_b"]
    out["daily_gross_return"] = w * m["daily_gross_return_a"] + (1 - w) * m["daily_gross_return_b"]
    cols = ["date", "strategy", "tf", "ticker", "approach", "test_year", "position", "daily_gross_return"]
    return out[cols].sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)


def write_derived(cfg, pos, params, sources, wall, extra=None):
    d = CL.OUT / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    pos.to_parquet(d / CR.OUTS[0], index=False)
    params.to_csv(d / CR.OUTS[1], index=False)
    man = {"name": cfg.name, "num": cfg.num, "config": cfg.describe(), "cfg": {k: str(v) for k, v in cfg.__dict__.items()}, "derived_from": sources,
           "cutoff": str(AI.L.CUTOFF.date()), "wall_sec": wall, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "sha256": {n: CR.sha(d / n) for n in CR.OUTS}, **(extra or {})}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))


def sources_sha(names, base=CL.OUT):
    return {n: CR.sha(Path(base) / n / CR.OUTS[0]) for n in names}


def run_meta(cfg, workers):
    t0 = time.time()
    run_pseudo(workers)
    poss = {n: rule_positions(n) for n in RULES}
    table = past_table(poss)
    DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(META_CSV, index=False)
    pos = assemble_meta(choice_of(table), {n: read_rows(CL.OUT / n / CR.OUTS[0]) for n in RULES})
    wall = round(sum(json.loads((PS_DIR / n / "manifest.json").read_text())["wall_sec"] for n in RULES) + time.time() - t0, 1)
    src = {**sources_sha(RULES), **{"pseudo/" + n: CR.sha(PS_DIR / n / CR.OUTS[0]) for n in RULES}}
    write_derived(cfg, pos, table.drop(columns="n_days"), src, wall, {"pseudo_years": list(PSEUDO)})
    return wall


def run_blend(cfg):
    t0 = time.time()
    for n in ("OB-040", "VSE-SR"):
        verify_sha(CL.OUT / n)
    pos = assemble_blend(read_rows(CL.OUT / "OB-040" / CR.OUTS[0]), read_rows(CL.OUT / "VSE-SR" / CR.OUTS[0]))
    params = pd.DataFrame([{"component": n, "weight": 0.5} for n in ("OB-040", "VSE-SR")])
    write_derived(cfg, pos, params, sources_sha(("OB-040", "VSE-SR")), round(time.time() - t0, 1))
    return round(time.time() - t0, 1)


def run_derived(cfg, workers):
    """Собирает вариант cfg.derived (meta | blend | mean3) из готовых выходов; возвращает секунды (для реестра)."""
    if cfg.derived == "mean3":                                # круг 7, № 79 (chest_k6)
        import chest_k6 as K6
        return K6.run_mean3(cfg)
    return run_meta(cfg, workers) if cfg.derived == "meta" else run_blend(cfg)


def check(bad):
    """Для --check: sha псевдо-выходов и выходов-источников; META и OBSH пересобираются и равны сохранённым; таблица выбора равна пересчёту."""
    if not META_CSV.exists():
        bad.append("krug4: нет meta_past.csv")
        return
    try:
        poss = {n: rule_positions(n) for n in RULES}
    except (SystemExit, FileNotFoundError) as e:
        bad.append(f"krug4: {e}")
        return
    table = past_table(poss)
    old = pd.read_csv(META_CSV, float_precision="round_trip")
    if not (len(old) == len(table) and (old[["strategy", "test_year", "rule", "chosen", "n_days"]].to_numpy() == table[["strategy", "test_year", "rule", "chosen", "n_days"]].to_numpy()).all()
            and np.allclose(old["sharpe_past"], table["sharpe_past"], atol=1e-12, rtol=0)):
        bad.append("krug4: meta_past.csv != пересчёт из выходов")
    got = assemble_meta(choice_of(table), {n: read_rows(CL.OUT / n / CR.OUTS[0]) for n in RULES})
    if not got.equals(pd.read_parquet(CL.OUT / "META-040" / CR.OUTS[0])):
        bad.append("krug4: META-040 != пересборка из выходов правил")
    blend = assemble_blend(read_rows(CL.OUT / "OB-040" / CR.OUTS[0]), read_rows(CL.OUT / "VSE-SR" / CR.OUTS[0]))
    if not blend.equals(pd.read_parquet(CL.OUT / "OBSH-040" / CR.OUTS[0])):
        bad.append("krug4: OBSH-040 != пересборка из OB-040 и VSE-SR")


if __name__ == "__main__":
    # известный ответ: выбор правила — по наибольшему Шарпу; ничья — раньше в списке
    t = pd.DataFrame([{"strategy": "S3", "test_year": 2022, "rule": "a", "chosen": 0}, {"strategy": "S3", "test_year": 2022, "rule": "b", "chosen": 1}])
    assert choice_of(t) == {("S3", 2022): "b"} and sharpe_net([1.0, 1.0, 1.0]) == 0.0
    print("OK")
