"""S-AL-EVAL (Ж-270; `S_AL_SPEC.md`, разд. 6.5–6.6): оценка S-AL. Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, исследовательский результат на изученной истории, не независимое подтверждение.
Реализована ветка непройденного допуска: AL-DEC-0д (допуск AL-SYN не пройден) и AL-DEC-0н (настройка AL-TUNE: Н.1 или Н.2 не выполнены) — реальных рядов нет, QLIKE не считается.
Читает только ключи CHECKPOINT (`S.AL.TUNE`, `S.AL.SYN`, `S.AL.registered`); ни одно число не вписано — все из ключей. Для допущенного исхода (N вырос) оценка — другой лист: `write_dec0` и `check` отказывают.
Публичное API:
- `KEY` = "S.AL.eval"; `DEC` = "S_AL_DEC.csv"; `MARK`; `dec0(cp) -> DataFrame` — две строки: `AL-DEC` (значение AL-DEC-0д | AL-DEC-0н, текст с частями и числами) и `ответ Ж-270` («не проверено»).
- `write_dec0(rep, ckpt)`: ключ `S.AL.eval` (written_at, outputs, code, decision, answer, csv sha256 допуска и настройки) пишется в CHECKPOINT ПЕРВЫМ (слиянием), затем таблица. Отказ: ключ уже есть; регистрации нет или N вырос (допуск пройден).
- `check_dec0(rep, ckpt) -> list` — только чтение: таблица = `dec0` по ключам; ключ `S.AL.eval` ↔ хэш таблицы; sha исходных CSV = ключам; `check()` — то же плюс sha256 файлов до и после.
Запуск: `python3 -W ignore -m models_v2.s18.al_eval [--write-dec0 | --check]`."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

from models_v2.s18 import al_reg as REG
from models_v2.s18 import r_reg as RR

ROOT = RR.ROOT
REP = Path(os.environ.get("AL_REP", ROOT / "docs/otchety/harj_struct"))
CKPT = Path(os.environ.get("AL_CKPT", RR.CKPT))
KEY, DEC, REPORT = "S.AL.eval", "S_AL_DEC.csv", "S_AL_REPORT.md"
MARK = "исследовательский результат на изученной истории, не независимое подтверждение; эксперимент предложен после диагностики AMD (Ж-269), Ж-270"
QUESTION = "даёт ли память по активности пользу сверх календарной при одинаковом способе обучения: «да» только при AL-DEC-1"


def num(x, f="%.4f") -> str:
    return (f % x).replace(".", ",").replace("-", "−")


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_sha() -> dict:
    code = Path(__file__).resolve().parent
    return {p.name: _sha(p) for p in sorted(code.glob("al_eval*.py")) + sorted(code.glob("al_doc*.py"))}


def _ps(b) -> str:
    return "пройдена" if b else "не пройдена"


def tune_text(t: dict) -> str:
    n2 = t["n2"]
    return "Н.1 (технический) %s: месяцев %d, ничьих %d, изменено %d; Н.2 %s: d̄ = %s [%s; %s]" % (_ps(t["n1_ok"]), t["n1_months"], t["n1_ties"], t["n1_changed"], _ps(n2["passed"]), num(n2["d_bar"]), num(n2["lo"]), num(n2["hi"]))


def syn_text(s: dict) -> str:
    a, a1, v, th = s["a"], s["a1"], s["v"], s["thresholds"]
    pa = "(а) S-mem: правило — нижняя граница 90 %% share_e,new ≥ %s и верхняя граница Δe(AL−ALP) < 0; share_e,new %s [%s; %s], Δe(AL−ALP) %s, верх %s — %s" % (
        num(th["share_min"], "%g"), num(a["Y.mem.new.share_e.mean"], "%.3f"), num(a["Y.mem.new.share_e.lo"], "%.3f"), num(a["Y.mem.new.share_e.hi"], "%.3f"), num(a["Y.mem.new.d_AM_AMP_e.mean"], "%.5f"), num(a["Y.mem.new.d_AM_AMP_e.hi"], "%.5f"), _ps(a["passed"]))
    pb = "(а′) S-int: правило — нижняя граница 90 %% share_e,new ≥ %s; share_e,new %s [%s; %s] — %s" % (num(th["share_min"], "%g"), num(a1["Y.int.new.share_e.mean"], "%.3f"), num(a1["Y.int.new.share_e.lo"], "%.3f"), num(a1["Y.int.new.share_e.hi"], "%.3f"), _ps(a1["passed"]))
    pc = "(в) S-null: правило — средние ΔQ(AL−ALT) и ΔQ(ALP−ALT) ≥ %s %%; ΔQ(AL−ALT) %s %%, ΔQ(ALP−ALT) %s %% — %s" % (num(th["null_min_pct"], "%g"), num(v["Y.null.dq_new_AM_ALT_pct"], "%+.3f"), num(v["Y.null.dq_new_AMP_ALT_pct"], "%+.3f"), _ps(v["passed"]))
    return "%s; %s; %s" % (pa, pb, pc)


def dec0(cp: dict) -> pd.DataFrame:
    """Исход непройденного допуска по ключам: настройка не пройдена → AL-DEC-0н; иначе S.AL.SYN.admitted = False → AL-DEC-0д; иначе отказ."""
    br = REG.branch(cp)
    if br == "ok":
        raise SystemExit("AL-DEC-0 не применим: настройка и допуск пройдены")
    if br == "tune":
        code, cond, txt = "AL-DEC-0н", "AL-TUNE: Н.1 или Н.2 не выполнены", "новая процедура не сделала задуманного на настроечном наборе (%s); пилот не запускался" % tune_text(cp[REG.TUNE])
    else:
        code, cond, txt = "AL-DEC-0д", "AL-SYN: admitted = False", "допуск AL-SYN не пройден (части: %s); пилот не запускался" % syn_text(cp[REG.SYN])
    return pd.DataFrame([dict(id="AL-DEC", condition=cond, value=code, threshold="—", passed=False, text=txt),
                         dict(id="ответ Ж-270", condition=QUESTION, value="не проверено", threshold="—", passed=False, text="не проверено: %s, память по активности сверх календарной на реальных данных не проверялась" % code)])


def _text(cp: dict) -> str:
    return "# %s\n# S-AL не запускался\n" % MARK + dec0(cp).to_csv(index=False, lineterminator="\n")


def _own(cp: dict) -> dict:
    own = cp.get(REG.KEY)
    if not (isinstance(own, dict) and own.get("n") is not None and own.get("n") == own.get("n_base") and own.get("n_wide") == own.get("n_wide_base") and own.get("syn") is False):
        raise SystemExit("S.AL.registered: нет ключа или допуск пройден (N вырос) — AL-DEC-0 не применим")
    return own


def _dump(cp: dict) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def write_dec0(rep: Path = REP, ckpt: Path = CKPT) -> str:
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    if _dump(cp) != ckpt.read_text(encoding="utf-8"):
        raise SystemExit("CHECKPOINT.json: формат не indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("ключ S.AL.eval уже есть — перезапись отказана")
    _own(cp)
    tx = _text(cp)
    code = dec0(cp).loc[0, "value"]
    cp[KEY] = dict(written_at=RR.now_text(), outputs={DEC: _sha_text(tx)}, code=code_sha(), decision=code, answer="не проверено", tune_csv_sha256=cp[REG.TUNE]["csv_sha256"],
                   syn_written_at=cp.get(REG.SYN, {}).get("written_at"), syn_csv_sha256=cp.get(REG.SYN, {}).get("csv_sha256"), n=cp[REG.KEY]["n"], n_wide=cp[REG.KEY]["n_wide"])
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)                                   # ключ — первым
    (rep / DEC).write_text(tx, encoding="utf-8")
    return tx


REASON = "подписи рядов по разд. 5.6 (замечание тестировщика %02d.%02d)" % (14, 11)    # дата замечания — метка, не результат
OLD_LABELS = (("], Δe(AL−ALP) ", "], Δe(AM−AMP) "), ("; ΔQ(AL−ALT) ", "; Δ(AM−ALT) "), (", ΔQ(ALP−ALT) ", ", Δ(AMP−ALT) "))   # (новое, прежнее): только в части с числами


def amend_labels(rep: Path = REP, ckpt: Path = CKPT) -> str:
    """Одноразово: заменяет только подписи рядов в `S_AL_DEC.csv` (числа, коды, admitted — те же); ключ получает amended_at, amended_reason, text_before. До записи — проверка, что старый текст = новый с прежними подписями."""
    raw = ckpt.read_text(encoding="utf-8")
    cp = json.loads(raw)
    k, p = cp.get(KEY), rep / DEC
    if not isinstance(k, dict) or "amended_at" in k:
        raise SystemExit("нет ключа S.AL.eval или правка подписей уже выполнена — отказ")
    old, new = p.read_text(encoding="utf-8"), _text(cp)
    back = new
    for a, b in OLD_LABELS:
        back = back.replace(a, b)
    if k.get("outputs") != {DEC: _sha_text(old)} or back != old or new == old:
        raise SystemExit("правка подписей отказана: старый текст не равен новому с прежними подписями (изменилось не только подписи)")
    k.update(amended_at=RR.now_text(), amended_reason=REASON, text_before=old, outputs={DEC: _sha_text(new)})
    tmp = ckpt.with_suffix(".json.tmp")
    tmp.write_text(_dump(cp), encoding="utf-8")
    tmp.replace(ckpt)
    p.write_text(new, encoding="utf-8")
    return new


def check_dec0(rep: Path = REP, ckpt: Path = CKPT) -> list:
    cp = json.loads(ckpt.read_text(encoding="utf-8"))
    k, p, tx = cp.get(KEY) or {}, rep / DEC, _text(cp)
    bad = ["DEC-0: таблица ≠ dec0 по ключам"] * (not (p.exists() and p.read_text(encoding="utf-8") == tx))
    bad += ["DEC-0: ключ S.AL.eval ≠ таблице"] * (k.get("outputs") != {DEC: _sha_text(tx)} or k.get("decision") != dec0(cp).loc[0, "value"] or k.get("answer") != "не проверено")
    for key, name in ((REG.TUNE, "S_AL_TUNE.csv"), (REG.SYN, "S_AL_SYN.csv")):
        f = rep / name
        want = (cp.get(key) or {}).get("csv_sha256")
        bad += ["sha %s ≠ ключу %s" % (name, key)] * (want is not None and (not f.exists() or _sha(f) != want))
    bad += ["N в ключе S.AL.eval ≠ S.AL.registered (N вырос или подменён)"] * (k.get("n") != cp[REG.KEY]["n"] or k.get("n_wide") != cp[REG.KEY]["n_wide"] or cp[REG.KEY]["n"] != cp[REG.KEY]["n_base"])
    return bad


def _hashes(rep: Path, ckpt: Path) -> dict:
    return {str(p): _sha(p) for p in (rep / DEC, rep / REPORT, ckpt) if p.exists()}


def check(rep: Path = REP, ckpt: Path = CKPT) -> list:
    h0 = _hashes(rep, ckpt)
    _own(json.loads(ckpt.read_text(encoding="utf-8")))
    bad = check_dec0(rep, ckpt)
    return bad + ([] if _hashes(rep, ckpt) == h0 else ["--check изменил выходы (AL-M9)"])


if __name__ == "__main__":
    if "--write-dec0" in sys.argv:
        write_dec0()
        print("AL-DEC-0 записан")
    elif "--amend-labels" in sys.argv:
        amend_labels()
        print("подписи рядов исправлены (одноразово)")
    elif "--check" in sys.argv:
        b = check()
        d = dec0(json.loads(CKPT.read_text(encoding="utf-8")))
        print("%s: %s\nответ Ж-270: %s" % (d.loc[0, "value"], d.loc[0, "text"], d.loc[1, "text"]))
        print("S-AL eval --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write-dec0 или --check")
