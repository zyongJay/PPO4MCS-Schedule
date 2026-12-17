"""Transactional log boundaries for MAPPO batch-boundary checkpoints."""
import hashlib
from pathlib import Path
import shutil
import tempfile

FILES = ('training_log.csv', 'updates.csv', 'validation.csv', 'validation_scenarios.csv',
         'credit_events.jsonl', 'business_events.jsonl')


def digest_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def capture_logs(output):
    return {name: dict(size=(output / name).stat().st_size,
                      sha256=digest_file(output / name))
            if (output / name).exists() else dict(size=0, sha256=hashlib.sha256(b'').hexdigest())
            for name in FILES}


def restore_logs(output, committed):
    if set(committed) != set(FILES):
        raise ValueError('Incomplete committed logs')
    changes = []
    for name in FILES:
        path = output / name
        data = path.read_bytes() if path.exists() else b''
        n = committed[name]['size']
        if n < 0 or len(data) < n or hashlib.sha256(data[:n]).hexdigest() != committed[name]['sha256']:
            raise ValueError('Damaged committed log: ' + name)
        if len(data) > n or (not n and path.exists()):
            changes.append((path, data[:n]))
    if changes:
        (output / 'recovery').mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='uncommitted_', dir=output / 'recovery'))
        for path, prefix in changes:
            shutil.copy2(path, backup / path.name)
            if prefix:
                tmp = path.with_suffix('.restore.tmp'); tmp.write_bytes(prefix); tmp.replace(path)
            else:
                path.unlink()
