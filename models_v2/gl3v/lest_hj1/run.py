"""LEST HJ1: командная строка. `--register` (12 пар до счёта), `--run` (контроль воспроизведения → dev → full → таблица В2 → запись рядов, результатов реестра и выходов),
проверки только читают: `--reg-check`, `--out-check`, `--series-check`. Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий. Неизвестный флаг — отказ без записи (класс № 212 в).
Зёрен нет (МНК детерминирован); один процесс."""
from __future__ import annotations

import json
import sys

import pandas as pd

from . import b2, calc, ctl, out, reg, spec as S

REG_BEFORE = S.OUT / "REG_BEFORE.json"
NOT_DONE = ["Независимая проверка (раздел П задания) — не выполнялась: это шаг проверяющего после расчётчика.",
            "Заморозка в FIX, правка `FIX_h*.json`, `--freeze` — не делались (запрещены заданием); таблицы и отчёты выпуска не менялись.",
            "S14 Cj — не регистрируется и не считается (карточка, разд. 5): недостижима выше опоры K1E1.",
            "2022–2025 как отдельный просмотр и выборка 2026 — не считались и не открывались."]
DEVIATIONS = ["Окно full — по дате цели: у сохранённого ряда K1E1 последние строки (дата 2025-12-30) имеют цель t⁺ в 2026 году; панель читается с отсечкой 31.12.2025, поэтому наш full на эти строки короче"
              " сохранённого; опора K1E1 на full — наш пересчёт (совпал с сохранённым на общих ключах). М17 full сохранённого ряда — только в контроле метрики; число строк — в разделе «Контроль воспроизведения».",
              "Full посчитан у всех 12 ступеней (карточка, разд. 9, п. 4) — чтобы справочные В1 и В3 были полны; выбор В2 по full не делался, ступени между собой по full не сравнивались.",
              "Регистрация — одна пара (id, h = 1) на ступень со scope dev: реестр различает пары по (id, h), а не по scope; ворота full — того же id.",
              "Хэш кода в регистрации покрывает spec.py, calc.py, b2.py, reg.py и используемые модули пакета; out.py и run.py (вывод таблиц) в хэш не входят — на числа не влияют."]


def cmd_register() -> list:
    S.OUT.mkdir(parents=True, exist_ok=True)
    if REG_BEFORE.exists():
        raise SystemExit("регистрация уже выполнялась (REG_BEFORE.json есть)")
    before = reg.counts()
    ids = reg.register_all()
    REG_BEFORE.write_text(json.dumps(before, indent=1), encoding="utf-8")
    return ids


def controls(frames: dict) -> tuple:
    """Контроль воспроизведения (допуски: метрика 1e-6, ряды 1e-9 по f); расхождение — SystemExit до любой записи. frames: {(name, window): кадр}."""
    lines, rec = [], json.loads(ctl.DEC.read_text())["steps"]
    mrep = ctl.metric_repro()
    for w, d in mrep.items():
        lines.append(f"метрика: М17 готового ряда K1E1 ({w}) нашей функцией {d['mine']:.8f}, записано {d['recorded']:.8f}, |Δ| = {d['abs_diff']:.1e} (допуск {ctl.TOL_M:g})")
        if not d["ok"]:
            raise SystemExit(f"контроль метрики провален: {w} {d}")
    for (name, w) in (("K1E1", "dev"), ("K1E1", "full"), ("E2", "dev"), ("G80", "dev"), ("G94", "dev")):
        c = ctl.compare(frames[(name, w)], ctl.read_stored(name, w))
        lines.append(f"ряд {name} {w}: строк {c['n_mine']} (сохранённый {c['n_stored']}), общих {c['n_common']}, только у сохранённого {c['only_stored']}"
                     f"{' (цель ' + c['only_stored_tp_max'] + ' позже 2025)' if c['only_stored'] else ''}, макс. отн. расхождение f {c['max_rel_f']:.1e} (допуск {ctl.TOL_F:g}), rv и tp равны: {c['rv_equal'] and c['tp_equal']}")
        if not c["ok"] or not (c["rv_equal"] and c["tp_equal"]):
            raise SystemExit(f"контроль воспроизведения провален: {name} {w}: {c}")
    for name, uid in (("DJ", "UPR11.HJ1.DJ"), ("DW", "UPR11.HJ1.DW")):
        want = next(s["m17_dev"] for s in rec if s["id"] == uid)
        L = b2.core.pair_losses([frames[(name, "dev")]], [frames[(name, "dev")]], S.H, "dev")
        mine = float(b2.m17.m17(b2.m17.per_ticker(L, ["a"], b2.WINDOWS["dev"]))["a"])
        lines.append(f"ступень {name} dev: М17 {mine:.10f}, записано в UPR11 ({uid}) {want:.10f}, |Δ| = {abs(mine - want):.1e}")
        if abs(mine - want) > ctl.TOL_F:
            raise SystemExit(f"контроль {name} провален: {mine} против {want}")
    return lines, mrep


def cmd_run() -> list:
    for s in S.STEPS:
        reg.need_registered(s)
    files = [p for s in S.ALL for w in ("dev", "full") for p in (S.series_path(s.name, w),) if p.exists()]
    if files or (S.REZ / "STUPENI.csv").exists():
        raise SystemExit(f"расчёт уже выполнялся: {[p.name for p in files]}")
    thr, gate_v, tgt = S.thresholds(), S.gate(), S.target()
    frames = {(s.name, w): calc.series_of(s, w) for s in S.ALL for w in ("dev", "full")}  # весь счёт — до первой записи
    ctl_lines, _ = controls(frames)
    devs = {s.name: b2.dev_stats(frames[(s.name, "dev")], frames[("K1E1", "dev")]) for s in S.ALL}
    fulls = {s.name: b2.full_stats(frames[(s.name, "full")], frames[("K1E1", "full")]) for s in S.ALL}
    rows = [b2.make_row(s, devs[s.name], fulls[s.name], tgt, thr, gate_v) for s in S.ALL]
    dec = b2.decide(rows)
    S.OUT.mkdir(parents=True, exist_ok=True)
    for s in S.ALL:
        for w in ("dev", "full"):
            p = S.series_path(s.name, w)
            frames[(s.name, w)].to_parquet(p, index=False)
            p.with_suffix(".json").write_text(json.dumps({"id": s.id, "stage": w, "groups": s.groups, "lam": s.lam, "code_sha": S.code_sha(), "n_rows": len(frames[(s.name, w)]),
                                                       "note": "пересчёт опоры K1E1 (контроль воспроизведения)" if s.base else "ступень лестницы HJ1 (В2)"}, indent=1, ensure_ascii=False), encoding="utf-8")
    for s in S.STEPS:
        reg.record(s, devs[s.name]["m17"])
    meta = {"card_sha": S.card_sha(), "code_sha": S.code_sha(), "inputs_sha": S.inputs_sha(), "reg_before": json.loads(REG_BEFORE.read_text()), "reg_after": reg.counts(),
            "controls": ctl_lines, "not_done": NOT_DONE, "deviations": DEVIATIONS}
    return out.write_all(rows, devs, dec, meta)


def cmd_series_check() -> list:
    """Только чтение: файлы рядов есть, в имени окно, dev-ряды не содержат цель позже 2021, full — позже 2025; даты не позже границ."""
    bad = []
    for s in S.ALL:
        for w in ("dev", "full"):
            p = S.series_path(s.name, w)
            if f".{w}." not in p.name or not p.exists():
                bad.append(f"{p.name}: нет файла или окна в имени")
                continue
            d = pd.read_parquet(p)
            try:
                calc.check_window(d, w)
            except calc.WindowError as e:
                bad.append(f"{p.name}: {e}")
    return bad


CHECKS = {"--reg-check": (reg.check, "зарегистрировано до счёта, результаты записаны: ok"), "--out-check": (out.check, "решение пересчитывается из STUPENI.csv: ok"),
          "--series-check": (cmd_series_check, "ряды в окне: ok")}


def main(argv: list) -> int:
    if len(argv) == 1 and argv[0] in CHECKS:
        fn, ok = CHECKS[argv[0]]
        bad = fn()
        print("\n".join(bad) if bad else ok)
        return 1 if bad else 0
    if argv == ["--register"]:
        print("\n".join(cmd_register()))
        return 0
    if argv == ["--run"]:
        print("\n".join(cmd_run()))
        return 0
    print("использование: --register | --run | --reg-check | --out-check | --series-check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
