
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

PROTOCOL = 'CA_TCL_V2_AUTO_1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'Frozen artifact changed: {path}')
    else:
        atomic_json(path, value)


@contextlib.contextmanager
def workspace_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.pipeline.lock').open('a+b') as f:
        try:
            if os.name == 'nt':
                import msvcrt
                f.seek(0); f.write(b'0'); f.flush(); f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another process holds the v2 workspace lock') from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def checkpoint_generation(stage, stage_identity, save_callback, epoch):

    stage = Path(stage)
    generation = stage/'recovery'/f'{epoch:06d}_{uuid.uuid4().hex}'
    generation.mkdir(parents=True)
    path = generation/'checkpoint.pt'
    save_callback(path)
    receipt = {'protocol': PROTOCOL, 'stage_identity': stage_identity,
               'epoch': epoch, 'sha256': digest(path)}
    atomic_json(generation/'receipt.json', receipt)
    committed = sorted((stage/'recovery').glob('*/receipt.json'), reverse=True)
    # Protect the newly committed generation and the previous valid one.
    valid = []
    for entry in committed:
        try:
            data = read_json(entry)
            if data['stage_identity'] == stage_identity and digest(entry.parent/'checkpoint.pt') == data['sha256']:
                valid.append(entry.parent)
        except (OSError, ValueError, KeyError):
            continue
    keep = {generation}
    for previous in valid:
        if len(keep) >= 2:
            break
        keep.add(previous)
    # Retention is confined to this new managed stage; never touch historical runs.
    for old in valid:
        if old not in keep:
            if old.resolve().parent != (stage/'recovery').resolve():
                raise RuntimeError('Unsafe checkpoint retention path')
            shutil.rmtree(old)
    return path


def latest_checkpoint(stage, stage_identity):
    stage = Path(stage)
    receipts = sorted((stage/'recovery').glob('*/receipt.json'), reverse=True)
    invalid = []
    for entry in receipts:
        try:
            data = read_json(entry)
            if data['protocol'] != PROTOCOL or data['stage_identity'] != stage_identity:
                raise RuntimeError(f'Foreign checkpoint identity: {entry}')
            path = entry.parent/'checkpoint.pt'
            if digest(path) == data['sha256']:
                if invalid:
                    print('RECOVERY: using previous committed checkpoint; invalid newer artifacts:', invalid, flush=True)
                return path, data
            invalid.append(str(entry))
        except (OSError, ValueError, KeyError) as exc:
            invalid.append(f'{entry}: {exc}')
    if receipts:
        raise RuntimeError(f'No verified resumable checkpoint remains: {invalid}')
    return None, None


def compact_completed_recovery(stage, stage_identity):

    stage = Path(stage)
    if not (stage/'training_complete.json').is_file() or not (stage/'verified.json').is_file():
        raise RuntimeError('Cannot compact an unverified or incomplete stage')
    latest, receipt = latest_checkpoint(stage, stage_identity)
    if latest is None:
        raise RuntimeError('Cannot compact without a valid recovery checkpoint')
    completion = read_json(stage/'training_complete.json')
    if completion['stage_identity'] != stage_identity or completion['checkpoint_sha256'] != receipt['sha256']:
        raise RuntimeError('Completion does not match latest recovery snapshot')
    if digest(stage/'best_model.pt') != completion['best_sha256']:
        raise RuntimeError('Best model mismatch; refusing cleanup')
    keep = latest.parent.resolve()
    for entry in (stage/'recovery').glob('*/receipt.json'):
        candidate = entry.parent
        if candidate.resolve() == keep:
            continue
        info = read_json(entry)
        if info.get('stage_identity') != stage_identity or info.get('protocol') != PROTOCOL:
            raise RuntimeError('Foreign recovery snapshot; refusing cleanup')
        if digest(candidate/'checkpoint.pt') != info.get('sha256'):
            raise RuntimeError('Corrupt recovery snapshot; refusing cleanup')
        if candidate.resolve().parent != (stage/'recovery').resolve():
            raise RuntimeError('Unsafe cleanup path')
        shutil.rmtree(candidate)
    return latest
