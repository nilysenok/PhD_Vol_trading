"""S-IV-REG (Ж-266, Ж-267; `S_IV_SPEC.md`, разд. 10): регистратор пяти рядов S-IV, S-IVC, S-IVL, S-IVP, S-IVF и сторож «реестр до прогноза». По образцу `rd_reg`.
Публичное API:
- `ROWS` / `IDS` — 5 строк разд. 10 (статус «допуск пройден»); `ROWS_NO` — те же со статусом «не запускалось»; `KEY` = "S.IV.registered"; `SYN` = "S.IV.SYN"; `IV_DIR`; `ADD` = 5, `ADD_WIDE` = 10.
- `base_n(ckpt) -> (n, n_wide)`: максимум по ключам `S.*.registered` (кроме своего); отказ, если таких нет.
- `register(now=None, trials, iv_dir, ckpt, spec) -> 5`: отказ ДО любой записи: есть `*.parquet` в `iv_dir` (№ 30); id уже в реестре; ключ уже есть; нет ключа `S.IV.SYN`; формат CHECKPOINT чужой.
  Допуск пройден: N = n_base + 5, N_wide = n_wide_base + 10; не пройден: статус «не запускалось», N = n_base. Одна `registered_at`; ключ сливается (прочие ключи побайтно); печатает n_base.
- `require(cfg, trials)`; `check(trials, iv_dir, ckpt) -> list` — только чтение: ровно 5 id (по id), одна `registered_at`, ключ (rows = 5, n, n_wide по допуску), статус строк по `S.IV.SYN`,
  прежняя часть реестра по prior_sha256, `registered_at` позже `S.IV.SYN.written_at`, раньше mtime любого parquet в `iv_dir` и раньше ключа `S.IV.eval`.
Запуск: `python3 -W ignore -m models_v2.s18.iv_reg [--check | --register]`."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import r_reg as RR

ROOT, TRIALS, COLS, now_text, CKPT = RR.ROOT, RR.TRIALS, RR.COLS, RR.now_text, RR.CKPT
SPEC = ROOT / "docs/otchety/harj_struct/S_IV_SPEC.md"
IV_DIR = ROOT / "data/regen/harj_struct/IV"
KEY, SYN, ADD, ADD_WIDE = "S.IV.registered", "S.IV.SYN", 5, 10
NOT_RUN = "не запускалось: допуск IV-SYN не пройден (Ж-266)"
_B = "F = F0/u, u = 1 + a + θᵀφ̃, φ = (ln F0/B_mix, π, g, ln RV_d/RV_m); QLIKE, λ‖θ‖², a без штрафа; Λ = {0; 1; 0,3; 0,1}, «2 из 3»"
ROWS = [
    ("S-IV", "S: коррекция обратной дисперсии над S-RCK (Ж-266)", _B, "5; включение 630", "кандидат на проверку; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6"),
    ("S-IVC", "S: постоянная калибровка S-RCK (контраст IV)", "F = F0·mean_T(RV/F0)", "1; включение 630", "контраст (не кандидат)"),
    ("S-IVL", "S: логарифмическая поправка S-RCK на признаках IV", "F = F0·exp(b + βᵀφ̃); QLIKE; то же правило", "5; включение 630", "контраст параметризации (не кандидат)"),
    ("S-IVP", "S: контроль IV — перестановка φ внутри года пула", "как S-IV, φ̃ обучения переставлен, seed SeedSequence([20261113, a])", "5; включение 630", "контроль (не кандидат)"),
    ("S-IVF", "S: IV без правила выбора (λ = 0,3)", "как S-IV, λ ≡ 0,3", "5; включение 630", "абляция (не кандидат)"),
]
IDS = tuple(r[0] for r in ROWS)
ROWS_NO = [(*r[:4], NOT_RUN) for r in ROWS]
assert len(ROWS) == 5 and len(set(IDS)) == 5
_read, _parquet, _dump, _t, _sha = RR._read, RR._parquet, RR._dump, RR._t, RR._sha


def base_n(cp: dict) -> tuple:
    ks = [k for n, k in cp.items() if n.startswith("S.") and n.endswith(".registered") and n != KEY and isinstance(k, dict) and "n" in k and "n_wide" in k]
    if not ks:
        raise SystemExit("в CHECKPOINT нет ключей S.*.registered — N не определить")
    return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)


def register(now: str | None = None, trials: Path = TRIALS, iv_dir: Path = IV_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> int:
    pq = _parquet(iv_dir)
    if pq:
        raise SystemExit("реестр позже прогноза: в %s уже есть %s — регистрация отказана" % (iv_dir, pq))
    have = sorted(set(IDS) & set(_read(trials)["id"]))
    if have:
        raise SystemExit("уже зарегистрированы: %s — повторная регистрация отказана" % have)
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if _dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("ключ %s уже есть в CHECKPOINT — регистрация отказана" % KEY)
    if not isinstance(cp.get(SYN), dict) or "admitted" not in cp[SYN]:
        raise SystemExit("нет ключа %s — регистрация отказана (допуск IV-SYN до реестра)" % SYN)
    adm = bool(cp[SYN]["admitted"])
    nb, wb = base_n(cp)     # отказ здесь — до любой записи
    add, addw = (ADD, ADD_WIDE) if adm else (0, 0)
    now, prior = now or now_text(), trials.read_bytes()
    with trials.open("a", encoding="utf-8", newline="") as fh:
        fh.write(("" if prior.endswith(b"\n") else "\n") + pd.DataFrame([dict(zip(COLS, (*r, now))) for r in (ROWS if adm else ROWS_NO)])[COLS].to_csv(index=False, header=False, lineterminator="\n"))
    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому
    cp[KEY] = dict(spec_sha256=_sha(spec), registered_at=now, n=nb + add, n_wide=wb + addw, n_base=nb, n_wide_base=wb, rows=len(ROWS), syn=adm, prior_bytes=len(prior), prior_sha256=hashlib.sha256(prior).hexdigest())
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    print("n_base = %d, n_wide_base = %d; N = %d, N_wide = %d; допуск %s; registered_at %s" % (nb, wb, nb + add, wb + addw, adm, now))
    return len(ROWS)


def require(cfg: str, trials: Path = TRIALS) -> None:
    if cfg not in set(_read(trials)["id"]):
        raise SystemExit("%s: нет в реестре ALL_TRIALS.csv — счёт отказан (реестр до прогноза)" % cfg)


def check(trials: Path = TRIALS, iv_dir: Path = IV_DIR, ckpt: Path = CKPT) -> list:
    cur = _read(trials)
    rows = cur[cur["id"].isin(IDS)]
    bad = []
    if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():
        bad.append("строк S-IV* в реестре %d из %d (ожидаются ровно id разд. 10)" % (len(rows), len(IDS)))
    reg = sorted(rows["registered_at"].unique())
    if len(reg) != 1:
        bad.append("registered_at не одна: %s" % reg)
    cp = json.loads(ckpt.read_text(encoding="utf-8")) if ckpt.exists() else {}
    k, syn = cp.get(KEY) or {}, cp.get(SYN) or {}
    adm = bool(syn.get("admitted"))
    ok = k.get("rows") == len(IDS) and [k.get("registered_at")] == reg and isinstance(k.get("n_base"), int) and isinstance(k.get("n_wide_base"), int)
    if not (ok and k.get("n") == k["n_base"] + (ADD if adm else 0) and k.get("n_wide") == k["n_wide_base"] + (ADD_WIDE if adm else 0) and k.get("syn") == adm):
        bad.append("ключ %s: %s (ожидается rows = 5, n = n_base + %d, n_wide = n_wide_base + %d, syn = %s)" % (KEY, k, ADD if adm else 0, ADD_WIDE if adm else 0, adm))
    want = {r[0]: r[4] for r in (ROWS if adm else ROWS_NO)}
    if any(want.get(i) != s for i, s in zip(rows["id"], rows["status"])):
        bad.append("статус строк не соответствует допуску %s" % SYN)
    raw = trials.read_bytes() if trials.exists() else b""
    if "prior_bytes" in k and hashlib.sha256(raw[: k["prior_bytes"]]).hexdigest() != k.get("prior_sha256"):
        bad.append("прежняя часть реестра изменена (sha256 первых %s байт ≠ записанному)" % k["prior_bytes"])
    if len(reg) == 1:
        st = RR._key_time(cp, SYN)
        bad += [] if st is None or _t(reg[0]) > st else ["registered_at не позже времени ключа %s" % SYN]
        ps = [iv_dir / n for n in _parquet(iv_dir)]
        if ps:
            first = min(dt.datetime.fromtimestamp(p.stat().st_mtime) for p in ps)
            bad += [] if _t(reg[0]) < first else ["registered_at %s не раньше mtime самого раннего parquet %s" % (reg[0], first)]
        kt = RR._key_time(cp, "S.IV.eval")
        bad += [] if kt is None or _t(reg[0]) < kt else ["registered_at не раньше времени ключа S.IV.eval"]
    return bad


if __name__ == "__main__":
    if "--check" in sys.argv:
        b = check()
        r = _read(TRIALS)
        r = r[r["id"].isin(IDS)]
        k = (json.loads(CKPT.read_text(encoding="utf-8")).get(KEY) or {})
        print("check %s: строк %d; registered_at %s; parquet в IV: %d; N %s / N_wide %s" % ("ok" if not b else "FAIL " + "; ".join(b), len(r), sorted(r["registered_at"].unique()), len(_parquet(IV_DIR)), k.get("n"), k.get("n_wide")))
        sys.exit(1 if b else 0)
    if "--register" in sys.argv:
        print("реестр S-IV: добавлено строк %d" % register())
    else:
        print("usage: python3 -W ignore -m models_v2.s18.iv_reg --check | --register")
        sys.exit(2)
