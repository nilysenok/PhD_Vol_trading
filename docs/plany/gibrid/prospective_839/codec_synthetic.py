"""Two fresh-process canonical archive reproducibility, synthetic beta only."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
import numpy as np
from models_v2.gl3v.gibrid import core839 as core, codec839 as codec


def worker(path):
    rng = np.random.default_rng(8394)
    index = np.repeat(np.arange(17), 24)
    origin = np.concatenate([np.arange(24)+i for i in range(17)])
    z, c, q = (rng.uniform(-1, 1, (len(index), n)) for n in (3, 3, 2))
    spec = core.design(index, origin, z, (c+1)/2, q, np.ones(17, bool), 'S')
    ratio = rng.lognormal(0, .3, len(index))
    beta, cert = core.solve(spec['x'], ratio, spec['weights'], spec['pen'])
    payload = codec.encode(beta)
    np.savez_compressed(path, **payload)
    with np.load(path, allow_pickle=False) as archive:
        decoded = codec.decode({k: archive[k] for k in archive.files})
    np.testing.assert_array_equal(decoded, beta)
    replay = core.moments(spec['x'], ratio, spec['weights'], spec['pen'], decoded)
    assert float(abs(replay['gradient']).max()) == cert['gradient_inf'] <= 1.e-11
    assert replay['raw'] == cert['raw'] and replay['delta'] == cert['delta']
    # The issued coefficients are an explicit float64 projection, not a second fit.
    np.testing.assert_array_equal(np.asarray(decoded, float), np.asarray(beta, float))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        worker(Path(sys.argv[2]))
        return
    with tempfile.TemporaryDirectory(prefix='gibrid839codec_') as directory:
        paths = [Path(directory)/f'fresh{i}.npz' for i in range(2)]
        for path in paths:
            subprocess.run([sys.executable, '-W', 'error', '-m',
                'docs.plany.gibrid.prospective_839.codec_synthetic', '--worker', str(path)], check=True)
        assert paths[0].read_bytes() == paths[1].read_bytes()
        digest = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    print('PASS: two fresh Decimal40 archives byte-identical; exact beta/certificate roundtrip SHA256='+digest)


if __name__ == '__main__':
    main()
