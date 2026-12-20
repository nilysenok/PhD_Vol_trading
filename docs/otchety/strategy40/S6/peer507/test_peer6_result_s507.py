"""Exercise the gate with fictitious objects. No file or Git methods can run."""
from io import BytesIO
from types import SimpleNamespace
import pytest
import peer6_result_s507 as task


class Protected:
    def __init__(self):
        self.opened=False
        self.f=BytesIO()

    def open(self,mode):
        if self.opened:
            raise FileExistsError
        self.opened=True
        assert mode=="xb"
        return self.f


@pytest.mark.parametrize("reason",["read","review","space","code","complete"])
def test_order(reason,monkeypatch):
    assert task.RESERVE==10*2**30 and task.files.LIMIT==2**17
    fake=Protected()
    monkeypatch.setattr(task,"JOURNAL",fake)
    events=[]
    monkeypatch.setattr(task.files,"log",lambda f,event,**args:events.append((event,args)))
    def step(tag):
        if tag==reason:
            raise ValueError(tag)
    def code():
        if events:
            step("code")
        return {"a":"x"}
    def begin(emit):
        assert len(events)==1 and events[0][0]=="START" and events[0][1]["N"]==21082
        step("read")
        return {"x":0}
    def finish(data):
        assert data=={"x":0}
        step("review")
        return {"done":1}
    monkeypatch.setattr(task,"code",code)
    monkeypatch.setattr(task,"space",lambda:step("space") if events else None)
    monkeypatch.setattr(task,"read",begin)
    monkeypatch.setattr(task,"review",finish)
    if reason=="complete":
        task.run()
        assert events[-1][0]=="SUCCESS"
    else:
        with pytest.raises(ValueError):
            task.run()
        assert events[-1][0]=="STOP" and events[-1][1]["reason"]==reason
    assert len(events)==2
    # Restore preconditions. Only the occupied receipt must prevent another START.
    monkeypatch.setattr(task,"code",lambda:{"a":"x"})
    monkeypatch.setattr(task,"space",lambda:None)
    with pytest.raises(FileExistsError):
        task.run()


@pytest.mark.parametrize("fail_at",[None,0,20,43])
def test_decode_after_last_hash(fail_at,monkeypatch):
    seen=[]
    events=[]
    refs={k:dict(bytes=3,sha=k,plain_bytes=10) for k in task.COLUMNS}
    def fake_read(path,limit,pin):
        if pin in refs:
            if len(seen)==fail_at:
                raise ValueError("seal")
            assert path.name==pin+".jsonl.gz" and limit==3
            seen.append(pin)
        return b"xyz"
    def decode(hashes,blobs,fields):
        assert events==["SEALED"] and len(hashes)==len(blobs)==len(seen)==44
        return {k:[1] for k in refs}
    monkeypatch.setattr(task.files,"checked",fake_read)
    monkeypatch.setattr(task,"verified_text",lambda x,y:None)
    monkeypatch.setattr(task,"check_blob",lambda p,pin:b"dummy")
    monkeypatch.setattr(task.delivery,"journal",lambda blob:refs)
    monkeypatch.setattr(task.delivery,"decode",decode)
    emit=lambda event,**kwargs:events.append(event)
    if fail_at is None:
        assert len(task.read(emit))==44 and events==["SEALED","DECODED"]
    else:
        with pytest.raises(ValueError,match="seal"):
            task.read(emit)
        assert not events


def test_space(monkeypatch):
    for margin in (-1,0,1):
        m=SimpleNamespace(free=task.RESERVE+task.files.LIMIT+margin)
        monkeypatch.setattr(task.shutil,"disk_usage",lambda path:m)
        if margin>0:
            task.space()
        else:
            with pytest.raises(ValueError):
                task.space()
