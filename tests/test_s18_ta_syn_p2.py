"""TA-SYN, тестировщик: предикаты проверок `ta_syn_chk` (Y.G1, TA-M10, TA-M14 в части `check_syn`). Пусто = всё верно. Пишут только во временный каталог (№ 145)."""
import pandas as pd
import pytest

import test_s18_ta_syn_h as H


def synth_files(tmp_path, S, RW):
    """Согласованные CSV и результат `admit` (фиктивный) во временном каталоге: строки и ключ — из `key_of`."""
    from models_v2.s18 import r_reg as RR
    v = {k: 0.0 for k in RW.ADM_KEYS}
    v.update({"S.speed.share_1.mean": 0.5, "S.speed.share_C.mean": 0.5, "S.speed.de.TA_TAP.mean": -0.1})
    rows = [("A.Q_or", 0.25, "допуск")] + [(k, x, "допуск") for k, x in v.items()]
    g = {1: .1, 2: .2, 3: .3, 4: .4}
    a = dict(plan=dict(k=4, k_bound=True, g_1=g, g_C=g, Q_or=0.25), rows=rows, adm=RW.admission(v), sec=1.5)
    csv, ck = tmp_path / "S_TA_SYN.csv", tmp_path / "CHECKPOINT.json"
    pd.DataFrame([(k, S._num(x), s) for k, x, s in rows], columns=["key", "value", "status"]).to_csv(csv, index=False, lineterminator="\n")
    return a, csv, ck, RR


def bad_check_syn(chk, S, RW, tmp_path, tamper=None):
    """Y.G1: `check_syn` на согласованных файлах пуст и вызывает `ta_syn.admit`; подмена значения CSV (tamper='csv') или `admitted` в ключе (tamper='admitted') — замечание."""
    a, csv, ck, RR = synth_files(tmp_path, S, RW)
    calls = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(S, "CSV", csv)
        m.setattr(chk, "CKPT", ck)
        m.setattr(S, "admit", lambda *x, **k: (calls.append(1), [S.run(sc, 4, reps=0) for sc in ("speed", "zero", "mean")], a)[2])   # боевой admit зовёт run (reps = 0: без счёта)
        cp = {S.KEY: S.key_of(a, "2026-11-14 10:00:00")}
        cp[S.KEY]["wall_sec"] = a["sec"]
        if tamper == "admitted":
            cp[S.KEY]["admitted"] = not cp[S.KEY]["admitted"]
        if tamper == "csv":
            df = pd.read_csv(csv, dtype=str, keep_default_na=False)
            df.loc[1, "value"] = repr(float(df.loc[1, "value"]) + 1e-9)
            df.to_csv(csv, index=False, lineterminator="\n")
            cp[S.KEY]["csv_sha256"] = H.sha(csv)         # ключ согласован с подменённым CSV: ловить обязан именно пересчёт значений
        ck.write_text(RR._dump(cp), encoding="utf-8")
        try:
            bad = chk.check_syn()
        except Exception as e:      # noqa: BLE001  — на честном коде падение = замечание, на мутанте — обнаружение
            bad = ["check_syn упал: %r" % e]
    return list(bad) + ([] if calls else ["check_syn не вызывает ta_syn.admit (пересчёт мимо боевого пути)"])


def bad_run_detects(chk, tmp_path):
    """TA-M10: `chk.run` обязан вернуть 1, если проверка изменила наблюдаемый файл."""
    f = tmp_path / "w.txt"
    f.write_text("a")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(chk, "WATCH", [f])
        rc = chk.run(lambda: (f.write_text("b"), [])[1], "t")
    return [] if rc == 1 else ["run не заметил запись в наблюдаемый файл"]


def bad_readonly(chk, fn, name="check"):
    """TA-M10: проверка `fn` через `chk.run` возвращает 0 и ничего не меняет в S_TA_SYN.csv, CHECKPOINT, ALL_TRIALS, TA/ и каталоге TA_WATCH_EXTRA (мой снимок до и после)."""
    before = H.snapshot()
    rc = chk.run(fn, name)
    return ([] if rc == 0 else ["код %d" % rc]) + ([] if H.snapshot() == before else ["проверка изменила файлы"])
