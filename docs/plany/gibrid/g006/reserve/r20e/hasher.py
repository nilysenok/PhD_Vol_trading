"""Opaque bytes only: no decoding, text operations or payload output."""
import hashlib,json,sys


def digest(source):
    value=hashlib.sha256();size=0
    while True:
        chunk=source.read(65536)
        if not chunk:break
        value.update(chunk);size+=len(chunk)
    return dict(sha256=value.hexdigest(),bytes_read=size)


if __name__=='__main__':
    try:print(json.dumps(digest(sys.stdin.buffer)))
    except Exception:
        print('HashStreamFailure',file=sys.stderr);sys.exit(1)
