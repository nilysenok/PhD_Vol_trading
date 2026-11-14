"""S-TA-DOC, тестировщик: помощники мутаций (копии в tmp_path; боевые файлы не пишутся)."""
import csv
import io
import re

import pytest

from models_v2.s18 import ta_doc as D
from tests import s18_ta_doc_helpers as H


@pytest.fixture
def cp(tmp_path):
    """Копия; отчёт копии = текущий вывод генератора (устаревший боевой файл не маскирует мутанты; честность боевого файла — в test_s18_ta_doc.py)."""
    rep, ck = H.clone(tmp_path)
    (rep / H.REPORT).write_text(D.current(rep, ck), encoding="utf-8")
    return rep, ck


def flags(rep, ck) -> list:
    try:
        return D.check(rep, ck)
    except (SystemExit, AssertionError, ValueError, KeyError) as e:
        return ["отказ: %r" % (e,)]


def rebuild(rep, ck) -> None:
    try:
        (rep / H.REPORT).write_text(D.current(rep, ck), encoding="utf-8")
    except (SystemExit, AssertionError, ValueError, KeyError):
        pass                                                      # генератор сам отказался — мутант пойман


def isolate(monkeypatch, rep, f) -> None:
    """Отчёт мутирован, пересборка «возвращает» тот же текст: ловить обязаны правила отчёта, не сравнение с пересборкой."""
    H.edit(rep / H.REPORT, f)
    txt = (rep / H.REPORT).read_text(encoding="utf-8")
    monkeypatch.setattr(D, "current", lambda *a, **k: txt)
    monkeypatch.setattr(D, "build", lambda *a, **k: txt)          # `check` сравнивает с `build(d)`, а не с `current`: без этого ловит сравнение, не правила


def set_dec(rep, ck, code, answer) -> None:
    """Согласованная подмена решения: CSV DEC, ключ S.TA.eval (decision, answer, sha), пересборка отчёта."""
    def f(s):
        s = re.sub(r"TA-DEC-\d", code, s)
        return re.sub(r"(?m)^(ответ Ж-269,[^\n]*?),(нет|да),", lambda m: "%s,%s," % (m.group(1), answer), s).replace("нет — " + code, answer + " — " + code)
    H.edit(rep / "S_TA_DEC.csv", f)
    j = H.load(ck)
    j["S.TA.eval"]["decision"], j["S.TA.eval"]["answer"] = code, answer
    H.dump(ck, j)
    H.resync(rep, ck)
    rebuild(rep, ck)


def set_cells(path, match, cells) -> None:
    """Меняет ячейки одной строки CSV (колонки по заголовку); комментарии `#` сохраняются; строка находится по `match(row_dict)`."""
    lines = path.read_text(encoding="utf-8").split("\n")
    body = [i for i, x in enumerate(lines) if x and not x.startswith("#")]
    rows = list(csv.reader([lines[i] for i in body]))
    head, hit = rows[0], 0
    for r, i in zip(rows[1:], body[1:]):
        if match(dict(zip(head, r))):
            for k, v in cells.items():
                r[head.index(k)] = v
            buf = io.StringIO()
            csv.writer(buf, lineterminator="").writerow(r)
            lines[i], hit = buf.getvalue(), hit + 1
    assert hit == 1, "строка для подмены найдена %d раз" % hit
    path.write_text("\n".join(lines), encoding="utf-8")


def consistent(rep, ck, name, match, cells) -> None:
    """Согласованная подмена ячейки таблицы: sha в ключе S.TA.eval пересчитан, отчёт пересобран генератором (№ 182 б)."""
    set_cells(rep / name, match, cells)
    H.resync(rep, ck)
    rebuild(rep, ck)
