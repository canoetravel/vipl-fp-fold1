"""Save a checked, compact handoff from immutable Fold 1 checkpoints without touching the run."""
import fcntl
import hashlib
import importlib.metadata as packages
import json
import os
import platform
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED

FOLD = Path(__file__).resolve().parent
PROJECT = FOLD.parent
EXPERIMENTS = PROJECT.parent
ARCHIVES = PROJECT / 'handoff'
OLD = Path(os.environ['VIPL_TOOLBOX_PARENT']).expanduser().resolve()
TOOLBOX = OLD / 'repro_assets_r1/rppg_toolbox'
AUTHOR = Path(os.environ['VITAL_AUTHOR_ROOT']).expanduser().resolve()
BASELINE = Path(os.environ['VIPL_FP_REFERENCE_ROOT']).expanduser().resolve() / 'variants/buaa_native60_v1/train_pub_fp.py'
TRAIN_HASH = '80b68d9bf1fcd91346e2d7c76d2d37c0bd40a436f89f588078c19b1fd3ca6e7d'
FRAMES_160 = os.environ.get('VIPL_RECONSTRUCTION_ROOT', '')
INTERVAL = 300

def obj(path):
    return json.loads(path.read_bytes())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def checksum(path):
    return digest(path.read_bytes())

def store_json(path, payload):
    temp = path.with_name('.' + path.name + '.' + str(os.getpid()))
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)

def supervisor_alive(pid):
    fs = Path('/proc') / str(pid)
    try:
        return (fs.stat().st_uid == os.getuid() and str(FOLD / 'supervise.py').encode() in (fs / 'cmdline').read_bytes()
                and (fs / 'stat').read_text().split()[2] not in ('T', 'X', 'Z'))
    except OSError:
        return False

def validated_files(name):
    """Return the latest committed checkpoint and its matching exported weights, when available."""
    phase = FOLD / 'runs' / name
    commits = sorted(phase.glob('epoch-???/commit.json'))
    if not commits:
        return {}, None
    commit = commits[-1]
    checkpoint = obj(commit)
    assert checkpoint['source_fingerprint'] == TRAIN_HASH and checkpoint['phase'] == name
    assert commit.parent.name == f"epoch-{checkpoint['epoch']:03d}"
    files = {
        phase / 'run_info.json': None,
        commit: None,
    }
    for rel, sha in checkpoint['files'].items():
        assert Path(rel).name == rel
        files[commit.parent / rel] = sha
    min_files = {'model.safetensors', 'optimizer.bin', 'scheduler.bin', 'random_states_0.pkl', 'random_states_1.pkl'}
    if name == 'adapt':
        min_files.add('model_1.safetensors')
    assert min_files <= set(checkpoint['files'])
    result = {
        'epoch': checkpoint['epoch'],
        'scheduler_steps': checkpoint['scheduler_steps'],
        'checkpoint_path': str(commit.relative_to(PROJECT)),
        'checkpoint_commit_sha256': checksum(commit),
        'source_fingerprint': checkpoint['source_fingerprint'],
    }
    finish = phase / 'final/provenance.json'
    if finish.exists():
        exported = obj(finish)
        assert exported['epoch'] == checkpoint['epoch']
        assert exported['snapshot_commit_sha256'] == result['checkpoint_commit_sha256']
        assert exported['source_fingerprint'] == TRAIN_HASH
        assert exported['run_info_sha256'] == checksum(phase / 'run_info.json')
        files[finish] = None
        for rel, proof in exported['exports'].items():
            assert Path(rel).name == rel
            files[finish.parent / rel] = proof['sha256']
        result['export_provenance_sha256'] = checksum(finish)
    return files, result

def snapshot():
    state = obj(FOLD / 'status.json')
    spec = obj(FOLD / 'execution.json')
    paths = {
        p: h for name, h in spec['programs'].items() for p in [FOLD / name]
    }
    paths[FOLD / 'execution.json'] = None
    paths[FOLD / 'progress.py'] = None
    paths[FOLD / 'export_handoff.py'] = None
    paths[PROJECT / 'HANDOFF.md'] = None
    paths.update({p: None for p in sorted((PROJECT / 'VIPL_fold').glob('fold[1-5].mat'))})
    paths.update({p: None for p in sorted((FOLD / 'manifests').glob('*.json'))})
    paths.update({p: None for p in sorted((PROJECT / 'transfer').glob('*.json'))})
    split = obj(FOLD / 'manifests/split.json')
    for mode in ('train', 'test'):
        p = FOLD / 'manifests' / (mode + '.json')
        paths[p] = split[mode]['sha256']
    for i, value in enumerate(split['definitions_sha256'], 1):
        paths[PROJECT / 'VIPL_fold' / f'fold{i}.mat'] = value
    phases = {}
    for name in ('wave', 'adapt'):
        selected, latest = validated_files(name)
        paths.update(selected)
        phases[name] = latest
        if latest:
            for f in sorted((FOLD / 'runs' / name).glob('epoch_???.json')):
                if int(f.stem.split('_')[1]) <= latest['epoch']:
                    paths[f] = None
    metrics = FOLD / 'evaluation/metrics.json'
    if metrics.is_file():
        paths[metrics] = None
        paths[FOLD / 'evaluation/factorizephys_VIPL_fold1.json'] = obj(metrics)['details_sha256']
    identity = {
        'phases': phases,
        'evaluation_sha256': checksum(metrics) if metrics.is_file() else None,
        'status': state['stage'] if state['stage'] in ('failed', 'complete') else None,
    }
    pointer = ARCHIVES / 'latest.json'
    if pointer.exists():
        old = obj(pointer)
        if (old['identity'] == identity and (ARCHIVES / old['archive']).is_file()
                and checksum(ARCHIVES / old['archive']) == old['archive_sha256']):
            return old, False
    if not phases['wave'] and not phases['adapt']:
        raise RuntimeError('No complete FP checkpoint yet')
    labels = [f"{name}_e{phases[name]['epoch']:03d}" for name in phases if phases[name]]
    base = 'vipl_fold1_' + '_'.join(labels) + '_' + time.strftime('%Y%m%d_%H%M%S')
    out = ARCHIVES / (base + '.zip')
    temp = ARCHIVES / ('.' + base + '.tmp')
    env = {name: packages.version(name) for name in ['torch', 'accelerate', 'numpy', 'scipy', 'transformers',
                                                     'neurokit2', 'safetensors']}
    log = Path(state['log']) if state.get('log') else None
    contents = {}
    with ZipFile(temp, 'x', compression=ZIP_DEFLATED, compresslevel=5) as z:
        def add(name, raw, expected=None):
            sha = digest(raw)
            if expected is not None and sha != expected:
                raise ValueError('File changed: ' + name)
            z.writestr(name, raw)
            contents[name] = sha
        for p, h in paths.items():
            assert p.resolve(strict=True) == p and p.is_file() and p.stat().st_uid == os.getuid()
            add(str(p.relative_to(PROJECT)), p.read_bytes(), h)
        for name, p, sha in (
            ('references/base_train_pub_fp.py', BASELINE, spec['base_sha256']),
            ('references/vital/metrics.py', AUTHOR / 'vital/metrics.py', '48250a76e3ad7c7742e6e39d638cf583bac14c9cc308d9432d07bb9b29bd87ed'),
            ('references/rppg_toolbox/neural_methods/model/FactorizePhys/FactorizePhys.py', TOOLBOX / 'neural_methods/model/FactorizePhys/FactorizePhys.py', '48c4f4dc0d7d117f7426f7ff09d7821081e34377737416a38361672d17672eb7'),
            ('references/rppg_toolbox/neural_methods/model/FactorizePhys/FSAM.py', TOOLBOX / 'neural_methods/model/FactorizePhys/FSAM.py', '1958265980756ab79a9e4154599ae118533c6dc7e3013458c88429fb9a273662'),
        ):
            add(name, p.read_bytes(), sha)
        if log and log.is_file() and log.parent == FOLD / 'logs':
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 16000))
                add('evidence/' + log.name + '.tail', stream.read())
        add('evidence/process_status.json', json.dumps(state, ensure_ascii=False, indent=2).encode())
        audit = {
            'exported_at': time.strftime('%FT%T%z'),
            'status': state['stage'],
            'identity': identity,
            'provenance': {
                'source_host': '161',
                'python': platform.python_version(),
                'packages': env,
                'data_161': str(PROJECT / 'records/VIPL'),
                'data_160': FRAMES_160 + '/records/VIPL',
                'official_fold_directory': str(PROJECT / 'VIPL_fold'),
                'models': {'vital': '76de840a3c4dc2c64d085659d39c0ff825b45a77',
                           'rppg_toolbox': 'b7500b848f84ad7f86e277b4612563b69f4f88f9'},
            },
            'member_sha256': contents,
        }
        z.writestr('SNAPSHOT.json', json.dumps(audit, indent=2, ensure_ascii=False))
    with ZipFile(temp) as z:
        assert set(z.namelist()) == set(contents) | {'SNAPSHOT.json'}
        assert all(digest(z.read(member)) == sha for member, sha in contents.items())
    os.link(temp, out)
    temp.unlink()
    response = {'archive': out.name, 'archive_sha256': checksum(out), 'bytes': out.stat().st_size,
                'exported_at': audit['exported_at'], 'identity': identity}
    store_json(pointer, response)
    return response, True

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--follow', action='store_true')
    arg = ap.parse_args()
    os.umask(0o077)
    ARCHIVES.mkdir(exist_ok=True)
    assert ARCHIVES.resolve() == ARCHIVES and ARCHIVES.stat().st_uid == os.getuid()
    with (ARCHIVES / 'export.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            data, new = snapshot()
            if new or not arg.follow:
                print(json.dumps(data, ensure_ascii=False), flush=True)
            state = obj(FOLD / 'status.json')
            if not arg.follow or state['stage'] in ('failed', 'complete') or not supervisor_alive(state['pid']):
                break
            time.sleep(INTERVAL)

if __name__ == '__main__':
    main()
