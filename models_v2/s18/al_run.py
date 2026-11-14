"""S-AL-RUN (Ж-270; `S_AL_SPEC.md`, разд. 7–8): прогон пяти рядов S-ALOT, S-ALT, S-ALO, S-AL, S-ALP на реальных данных (RV t⁺ читается здесь впервые — после регистрации и допуска AL-SYN).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. QLIKE и сравнения не считаются (лист AL-EVAL).
Публичное API:
- `gate()`: отказ (SystemExit), если `S.AL.registered` нет, ветка регистрации не "ok" (нет `S.AL.SYN.admitted` = True или не пройдены Н.1/Н.2), `al_reg.check()` не пуст, id не в реестре или sha `rck.parquet` чужой; вызывается ДО чтения RV.
- `FEATURES` = AMT → (alot: старая, alt: новая), AM → (alo, al), AMP → (None, alp): один `al_rule.walk2(am_walk.ctx(kind))` на вид признаков; порядок — AMT первым (вложение S-ALOT ≡ S-RCK проверяется в памяти до записи).
- `run(kind | "all")`: запись `AL/*.parquet` атомарно, отказ перезаписи; `rck.parquet` не трогается (sha до и после).
Запуск: `python3 -W ignore -m models_v2.s18.al_run --run AMT|AM|AMP|all`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import sys
import time

import pandas as pd

from models_v2.s18 import al_reg as REG
from models_v2.s18 import am_run as AR

torch.set_num_threads(1)
OUT, RCK, RCK_SHA16 = REG.AL_DIR, AR.RCK, AR.RCK_SHA16
FEATURES = {"AMT": ("alot", "alt"), "AM": ("alo", "al"), "AMP": (None, "alp")}


def gate() -> None:
    import json
    cp = json.loads(REG.CKPT.read_text(encoding="utf-8"))
    if REG.KEY not in cp:
        raise SystemExit("al_run: нет ключа %s — реестр до прогноза (№ 30), прогон отказан" % REG.KEY)
    if REG.branch(cp) != "ok":
        raise SystemExit("al_run: нет пройденных %s (Н.1, Н.2) и допуска %s (admitted = True) — прогон отказан" % (REG.TUNE, REG.SYN))
    bad = REG.check()
    if bad:
        raise SystemExit("al_run: al_reg --check: %s — прогон отказан" % "; ".join(bad))
    for i in REG.IDS:
        REG.require(i)
    if AR.rck_sha() != RCK_SHA16:
        raise SystemExit("al_run: sha256 rck.parquet %s ≠ %s (AL-M10) — прогон отказан" % (AR.rck_sha(), RCK_SHA16))


def _write(df: pd.DataFrame, name: str) -> None:
    p = OUT / ("%s.parquet" % name)
    if p.exists():
        raise SystemExit("al_run: %s уже есть — перезапись отказана" % p)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)


def run(which: str) -> dict:
    gate()
    from models_v2.s18 import al_rule as RU
    from models_v2.s18 import am_walk as W
    kinds, rck, info = list(FEATURES) if which == "all" else [which], pd.read_parquet(RCK), {}
    for kind in kinds:
        old_n, new_n = FEATURES[kind]
        if kind != "AMT" and not (OUT / "alot.parquet").exists():
            raise SystemExit("al_run: S-ALOT не записан — ряд %s отказан" % kind)
        before, t0 = AR.rck_sha(), time.time()
        res = RU.walk2(W.ctx(kind))
        if old_n == "alot":
            bad = AR.nest_bad(res["old"], rck)
            if bad:
                raise SystemExit("al_run: S-ALOT не вложен в S-RCK (R.G2) — стоп, файл не записан: %s" % "; ".join(bad))
        if AR.rck_sha() != before or before != RCK_SHA16:
            raise SystemExit("al_run: rck.parquet изменился во время прогона (AL-M10) — стоп, ничего не записано")
        for nm, key in ((old_n, "old"), (new_n, "new")):
            if nm:
                _write(res[key], nm)
        info[kind] = dict(sec=round(time.time() - t0, 1), n=len(res["new"]), tie_share=float(res["new"]["tie"].mean()))
        print(kind, info[kind], flush=True)
    return info


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "--run" and (a[1] in FEATURES or a[1] == "all"):
        run(a[1])
    else:
        sys.exit("usage: python3 -W ignore -m models_v2.s18.al_run --run AMT|AM|AMP|all")
