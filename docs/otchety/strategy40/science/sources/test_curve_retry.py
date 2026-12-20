import curve_check as r


def test_recheck(tmp_path,monkeypatch):
    folder=tmp_path.resolve()
    monkeypatch.setattr(r.c,'HERE',folder)
    code={}
    for k in ('a.py','b.py'):
        path=folder/k
        path.write_text('1')
        code[k]=r.c.digest(path)[1]
    assert r.unchanged(code)
    path.write_text('2')
    assert not r.unchanged(code)
