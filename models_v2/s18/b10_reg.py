"""S-B10-IMPL-3 (Ж-260; `S_B10_SPEC.md`, разд. 10.4, 11.1): регистратор пяти строк S-B10, S-B10P, S-B10F, S-B10C, S-B10S и сторож «реестр до прогноза». По образцу `rd_reg`, отказы — ДО первой записи.
Публичное API:
- `ROWS` / `IDS` — 5 строк разд. 11.1; `KEY` = "S.B10.registered"; `SPEC`, `B10_DIR` = data/regen/harj_struct/B10; `ADD` = 5, `ADD_WIDE` = 10.
- `base_n(ckpt) -> (n, n_wide)`: максимум по ключам `S.*.registered` (кроме своего; ключ с «n» и «n_wide»); отказ, если таких ключей нет.
- `register(now=None, trials=TRIALS, b10_dir=B10_DIR, ckpt=CKPT, spec=SPEC) -> 5`: отказ ДО любой записи: есть `*.parquet` в `b10_dir` (№ 30; `_part/` не в счёт); id уже в реестре; ключ уже есть; нет ключей `S.*.registered`; формат CHECKPOINT чужой.
  Дописывает 5 строк с одной `registered_at`, затем СЛИВАЕТ ключ в CHECKPOINT по свежему содержимому (прочие ключи не меняются, это проверяется; запись через `.tmp` и `replace`). Печатает N и N_wide.
- `require(cfg, trials=TRIALS)`; `check(trials, b10_dir, ckpt) -> list`, только чтение: ровно 5 id (по id, не по позиции), одна `registered_at`, ключ (rows = 5, n = n_base + 5, n_wide = n_wide_base + 10),
  прежняя часть реестра по prior_sha256, `registered_at` раньше mtime самого раннего parquet в `b10_dir` и раньше ключа `S.B10.eval`.
Запуск: `python3 -W ignore -m models_v2.s18.b10_reg [--check]`; без флага — регистрация (однократная)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import r_reg as RR

ROOT, TRIALS, COLS, now_text, CKPT = RR.ROOT, RR.TRIALS, RR.COLS, RR.now_text, RR.CKPT
SPEC = ROOT / "docs/otchety/harj_struct/S_B10_SPEC.md"
B10_DIR = ROOT / "data/regen/harj_struct/B10"
KEY, ADD, ADD_WIDE = "S.B10.registered", 5, 10
FORM = "F = B^(1−π̃)·C^π̃·e^{βg}; C = cfg8·𝓜_CK(θ); π̃ = expit(logit π^base + b_s), π^base — доверие X1 над выпущенными C; β — W5 над выпущенным X1; "
ROWS = [
    ("S-B10", "S: совместное обучение доверия π и поправки C под R (Ж-260)", FORM + "(θ, b) одной потерей ρ_κ уровня F с собственным PIT-состоянием; c = Q₀,₉₉, m; штраф λ(‖θ‖² + ‖ω⊙b‖²); Λ = {0; 0,1; 0,01; 0,001}; 3 блока × 126, 2 из 3",
     "8; включение 630", "кандидат на проверку; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD"),
    ("S-B10P", "S: контроль Ж-260 — обучение π при фиксированной C", "как S-B10 при θ ≡ 0 (C = cfg8), обучается только b", "2; включение 630", "контроль (не кандидат)"),
    ("S-B10F", "S: контроль Ж-260 — совместная конструкция без R", "(θ, b) как S-B10; L = mean ℓ(RV, F) + тот же штраф; λ ∈ {1e-4; 1e-3; 1e-2} по QLIKE уровня F на последних 126 закрытых парах, ничья — больший λ, < 252 пар — 1e-2; включение 2018-07-02",
     "8; λ PIT", "контроль (не кандидат)"),
    ("S-B10C", "S: диагностика — C под R при собственном состоянии доверия, b ≡ 0", "процедура S-RCK; π, β обучения — собственное PIT-состояние", "6; включение 630", "диагностика (не кандидат)"),
    ("S-B10S", "S: диагностика — последовательно: π под R поверх C S-RCK", "C = rck.C (выпущенный, не переобучается); обучается b, как S-B10P", "2; включение 630", "диагностика (не кандидат)"),
]
IDS = tuple(r[0] for r in ROWS)
assert len(ROWS) == 5 and len(set(IDS)) == 5
_read, _parquet, _dump, _t, _sha = RR._read, RR._parquet, RR._dump, RR._t, RR._sha


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def register(now: str | None = None, trials: Path = TRIALS, b10_dir: Path = B10_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> int:
    pq = _parquet(b10_dir)
    if pq:
        raise SystemExit("реестр позже прогноза: в %s уже есть %s — регистрация отказана" % (b10_dir, pq))
    have = sorted(set(IDS) & set(_read(trials)["id"]))
    if have:
        raise SystemExit("уже зарегистрированы: %s — повторная регистрация отказана" % have)
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % KEY)
    nb, wb = base_n(cp)     # отказ здесь — до любой записи
    now, prior = now or now_text(), trials.read_bytes()
    with trials.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if prior.endswith(b"\n") else "\n") + pd.DataFrame([dict(zip(COLS, (*r, now))) for r in ROWS])[COLS].to_csv(index=False, header=False, lineterminator="\n"))
    before = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому: ключи других листов не теряются
    cp = dict(before)
    cp[KEY] = dict(spec_sha256=_sha(spec), registered_at=now, n=nb + ADD, n_wide=wb + ADD_WIDE, n_base=nb, n_wide_base=wb, rows=len(ROWS), prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    after = json.loads(ckpt.read_text(encoding="utf-8"))
    if {k: v for k, v in after.items() if k != KEY} != before:
        raise SystemExit("CHECKPOINT: прочие ключи изменились при слиянии")
    print("N = %d (%d + %d), N_wide = %d (%d + %d); registered_at %s" % (nb + ADD, nb, ADD, wb + ADD_WIDE, wb, ADD_WIDE, now))
    return len(ROWS)


def require(cfg: str, trials: Path = TRIALS) -> None:
    if cfg not in set(_read(trials)["id"]):
        raise SystemExit("%s: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогноза)" % cfg)


def check(trials: Path = TRIALS, b10_dir: Path = B10_DIR, ckpt: Path = CKPT) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк S-B10* в реестре %d из %d (ожидаются ровно id разд. 11.1)" % (len(rows), len(IDS)))
    reg = sorted(rows["registered_at"].unique())
    if len(reg) != 1:
        bad.append("registered_at не одна: %s" % reg)
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k = cp.get(KEY) or {}
    ok = k.get("rows") == len(IDS) and [k.get("registered_at")] == reg and isinstance(k.get("n_base"), int) and isinstance(k.get("n_wide_base"), int)
    if not (ok and k.get("n") == k["n_base"] + ADD and k.get("n_wide") == k["n_wide_base"] + ADD_WIDE):
        bad.append("ключ %s в CHECKPOINT: %s (ожидается rows = 5, n = n_base + 5, n_wide = n_wide_base + 10, registered_at строк реестра)" % (KEY, k))
    raw = trials.read_bytes() if trials.exists() else b""
    if "prior_bytes" in k and hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() != k.get("prior_sha256"):
        bad.append("прежняя часть реестра изменена (sha256 первых %s байт ≠ записанному)" % k["prior_bytes"])
    ps = [b10_dir / n for n in _parquet(b10_dir)]
    if ps and len(reg) == 1:
        first = min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps)
        bad += [] if _t(reg[0]) < first else ["registered_at %s не раньше mtime самого раннего parquet %s" % (reg[0], first)]
        kt = RR._key_time(cp, "S.B10.eval")
        bad += [] if kt is None or _t(reg[0]) < kt else ["registered_at не раньше времени ключа S.B10.eval"]
    return bad


if __name__ == "__main__":
    if "--check" in sys.argv:
        b = check()
        r = _read(TRIALS)
        r = r[r["id"].isin(IDS)]
        k = (json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {})
        print("check %s: строк %d; registered_at %s; parquet в B10: %d; N %s / N_wide %s" % ("ok" if not b else "FAIL " + "; ".join(b), len(r), sorted(r["registered_at"].unique()), len(_parquet(B10_DIR)), k.get("n"), k.get("n_wide")))
        sys.exit(1 if b else 0)
    print("реестр S-B10: добавлено строк %d" % register())
