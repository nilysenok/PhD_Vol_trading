"""One authorized DNS diagnostic and verified TLS handshake; absolutely no HTTP."""
from pathlib import Path
from datetime import datetime,timezone
import socket,ssl,hashlib,json,time
ROOT=Path(__file__).resolve().parent

def main():
    p=ROOT/'CONNECTIVITY.json'
    if p.exists():raise RuntimeError('Diagnostic already performed; no automatic repetition')
    host='alfred.stlouisfed.org';started=time.monotonic()
    result=dict(host=host,port=443,started_utc=datetime.now(timezone.utc).isoformat(),http_requests=0,
        allowed_tls_handshakes=1,tls_handshake_attempted=False,old_failure_reason_reconstructed=False)
    try:
        addresses=socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
        result['dns_addresses']=[dict(family=a[0].name,address=a[4][0]) for a in addresses]
        ipv4=[a for a in addresses if a[0]==socket.AF_INET]
        family,kind,protocol,canonical,address=(ipv4 or addresses)[0]
        context=ssl.create_default_context();assert context.check_hostname and context.verify_mode==ssl.CERT_REQUIRED
        result['tls_handshake_attempted']=True
        with socket.socket(family,kind,protocol) as raw:
            raw.settimeout(5);raw.connect(address)
            with context.wrap_socket(raw,server_hostname=host) as verified:
                result.update(tls_verified=True,tls_version=verified.version(),
                    certificate_sha256=hashlib.sha256(verified.getpeercert(binary_form=True)).hexdigest())
    except Exception as e:
        result.update(error_type=type(e).__name__,errno=getattr(e,'errno',None),detail=str(e)[:300])
    result.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.monotonic()-started)
    p.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
