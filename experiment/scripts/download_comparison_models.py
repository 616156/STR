"""Download pinned public ModelScope files with resumable ranges and SHA256 checks.

No credentials or remote Python code are used. Run from any working directory.
"""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

ROOT = Path(__file__).resolve().parents[2] / 'experiment/cache/models'
MODELS = {
    'Llama-3.1-8B-Instruct': 'LLM-Research/Meta-Llama-3.1-8B-Instruct',
    'Llama-3.2-3B-Instruct': 'LLM-Research/Llama-3.2-3B-Instruct',
    'Qwen2.5-7B-Instruct': 'Qwen/Qwen2.5-7B-Instruct',
}
LOCAL = threading.local()
BLOCK = 64 * 1024 * 1024


def session():
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
        LOCAL.session.trust_env = False
    return LOCAL.session


def emit(**kw):
    print(json.dumps(kw), flush=True)


def save(path, obj):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def request(url, **kw):
    r = session().get(url, timeout=(30, 60), **kw)
    r.raise_for_status()
    return r


def fetch_range(task):
    url, dest, start, end, total = task
    expected = end - start + 1
    if dest.exists() and dest.stat().st_size == expected:
        return expected
    for attempt in range(5):
        try:
            with request(url, headers={'Range': f'bytes={start}-{end}'}, stream=True) as r:
                assert r.status_code == 206
                assert r.headers.get('Content-Range') == f'bytes {start}-{end}/{total}'
                tmp = dest.with_suffix('.partial')
                with tmp.open('wb') as f:
                    for block in r.iter_content(2 * 1024 * 1024):
                        f.write(block)
                assert tmp.stat().st_size == expected
                tmp.replace(dest)
                return expected
        except Exception as e:
            # Do not log signed URLs from exception messages.
            emit(event='range_retry', file=dest.parent.name, start=start,
                 attempt=attempt + 1, error_type=type(e).__name__)
            if isinstance(e, requests.HTTPError) and e.response.status_code in (401, 403):
                raise RuntimeError('Source access denied') from None
            time.sleep(min(2 ** attempt, 16))
    raise RuntimeError('Range retries exhausted')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent resumes from writing the same range files.
    import fcntl
    lock = (ROOT / '.download.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs, big, summaries = [], [], {}
    for name, repo in MODELS.items():
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        meta = folder / 'download_manifest.json'
        base = 'https://www.modelscope.cn/api/v1/models/' + repo
        if meta.exists():
            manifest = json.loads(meta.read_text())
            assert manifest['repository'] == repo
        else:
            data = request(base + '/repo/files', params={'Revision': 'master', 'Recursive': 'true'}).json()
            assert data['Success']
            files = [x for x in data['Data']['Files'] if x['Type'] == 'blob'
                     and '/' not in x['Path'] and x['Path'] != '.gitattributes'
                     and not x['Path'].endswith('.py')]
            assert files and all(x.get('Sha256') for x in files)
            manifest = dict(repository=repo, source='ModelScope', files=files,
                            pinned_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                            status='DOWNLOADING', path=str(folder))
            save(meta, manifest)
        summaries[name] = manifest
        for info in manifest['files']:
            target = folder / info['Path']
            if target.exists() and target.stat().st_size == info['Size'] and sha(target) == info['Sha256']:
                emit(event='verified_existing', model=name, file=info['Path'])
                continue
            endpoint = base + '/repo'
            params = {'Revision': info['Revision'], 'FilePath': info['Path']}
            if info['Size'] <= BLOCK:
                with request(endpoint, params=params, stream=True) as r:
                    temp = target.with_name(target.name + '.partial')
                    with temp.open('wb') as f:
                        for block in r.iter_content(1024 * 1024):
                            f.write(block)
                assert temp.stat().st_size == info['Size'] and sha(temp) == info['Sha256'], info['Path']
                temp.replace(target)
                emit(event='verified', model=name, file=info['Path'])
            else:
                with request(endpoint, params=params, allow_redirects=False) as r:
                    assert r.status_code == 302
                    url = r.headers['Location']
                chunks = folder / '.ranges' / info['Path']
                chunks.mkdir(parents=True, exist_ok=True)
                parts = []
                for start in range(0, info['Size'], BLOCK):
                    end = min(info['Size'], start + BLOCK) - 1
                    dest = chunks / f'{start}-{end}'
                    parts.append(dest)
                    jobs.append((url, dest, start, end, info['Size']))
                big.append((name, target, info, parts))
    emit(event='download_start', ranges=len(jobs), bytes=sum(x[3]-x[2]+1 for x in jobs), workers=8)
    start_time = time.monotonic()
    completed = 0
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_range, job) for job in jobs]
        for i, future in enumerate(cf.as_completed(futures), 1):
            completed += future.result()
            if i % 8 == 0 or i == len(jobs):
                emit(event='progress', ranges_done=i, ranges_total=len(jobs), bytes_done=completed,
                     elapsed_seconds=round(time.monotonic()-start_time, 1))
    for name, target, info, parts in big:
        temp = target.with_name(target.name + '.assembled')
        h = hashlib.sha256()
        with temp.open('wb') as out:
            for part in parts:
                with part.open('rb') as inp:
                    for block in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                        h.update(block)
                        out.write(block)
        assert temp.stat().st_size == info['Size'] and h.hexdigest() == info['Sha256'], target.name
        temp.replace(target)
        for part in parts:
            part.unlink()
        parts[0].parent.rmdir()
        emit(event='verified', model=name, file=target.name, sha256=h.hexdigest())
    for name, manifest in summaries.items():
        manifest['status'] = 'FILES_SHA256_VERIFIED'
        save(ROOT / name / 'download_manifest.json', manifest)
    save(ROOT / 'download_summary.json', summaries)
    emit(event='complete', models=list(summaries))


if __name__ == '__main__':
    main()
