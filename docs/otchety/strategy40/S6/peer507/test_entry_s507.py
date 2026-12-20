"""No actual receipt or inputs. All calls to the static reader are replaced."""
from io import BytesIO
from pathlib import Path
import json
import pytest
import matrix_s507 as m


def test_log():
    class Fake(BytesIO):
        def fileno(self):
            return 0
    f=Fake()
    with pytest.MonkeyPatch.context() as monkey:
        monkey.setattr(m.os,"fsync",lambda *_:None)
        m.log(f,"START",trial="01")
        with pytest.raises(ValueError):
            m.log(f,"SUCCESS",too_long="w"*m.LIMIT)
    row=json.loads(f.getvalue())
    assert row["event"]=="START" and row["calls"]==0


@pytest.mark.parametrize("defect",["","text","journal","last","decode","tail"])
def test_fetch(monkeypatch,defect):
    files=[]
    journal=[]
    decoded=[]
    def fake(p,limit,target):
        files.append(p)
        if p.suffix==".gz":
            assert p.parent.name==m.MATRIX_NAME and p.name.removesuffix(".jsonl.gz") in m.COLUMNS
            assert limit==5 and target=="a"*64
            return b"broken" if defect=="last" and p.name=="windows.jsonl.gz" else b"first"
        if p.parent.name=="tmp":
            assert p.name==m.MATRIX_NAME+".jsonl" and target==m.MATRIX
            if defect=="journal":
                raise ValueError()
        elif defect=="text":
            raise ValueError()
        return b"x"
    def unpack(data,spec,keys):
        assert len(files)==4+1+44
        decoded.append(keys)
        if defect=="decode" or (defect=="tail" and len(decoded)==44):
            raise ValueError()
        return [keys]
    monkeypatch.setattr(m,"checked",fake)
    monkeypatch.setattr(m,"verified_text",lambda *_:dict(matrix={k:k for k in m.COLUMNS}))
    monkeypatch.setattr(m,"manifest",lambda *_:{k:dict(bytes=5,sha="a"*64,plain_bytes=10) for k in m.COLUMNS})
    monkeypatch.setattr(m,"restore",unpack)
    def call():
        return m.fetch(lambda e,**kwargs:journal.append(e),Path("texts"),Path("tmp"))
    if defect:
        with pytest.raises(ValueError):
            call()
        assert "DECODED" not in journal
        if defect in ("text","journal","last"):
            assert not decoded
    else:
        assert set(call())==m.COLUMNS
        assert journal==["SEALED","DECODED"] and len(decoded)==44
