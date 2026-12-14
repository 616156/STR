"""Fetch pinned official Gemma Scope 2 all-layer TC assets; never initializes CUDA.

Official `big` is a layer-dependent L0 tier. Preserve every threshold/config
unchanged; do not mix the historical four-layer-subset TC into this scan.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiment/outputs/reviewer_str_layer_scan_20261118'
CACHE = ROOT / 'experiment/cache/reviewer_str_layer_scan_20261118'
REPO = 'google/gemma-scope-2-4b-it'
REV = '3e94b68be95290aada5b7525cf431d3040f81bb1'
FAMILY = 'transcoder_all'
CHUNK = 16 << 20
PARAM_BYTES = 335686016


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_bytes(content)
    tmp.replace(path)


def dump(path, value):
    atomic(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def get(url):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            return response
        except requests.RequestException as e:
            if attempt == 3:
                raise RuntimeError(f'Public asset metadata request failed: {type(e).__name__}') from None
            time.sleep(1 + attempt)


def metadata(layer):
    name = f'layer_{layer}_width_16k_l0_big'
    prefix = f'{FAMILY}/{name}'
    source = f'https://huggingface.co/{REPO}/resolve/{REV}/{prefix}'
    tree_url = f'https://huggingface.co/api/models/{REPO}/tree/{REV}/{prefix}'
    tree = get(tree_url).json()
    files = {entry['path'].rsplit('/', 1)[-1]: entry for entry in tree}
    param = files['params.safetensors']
    config_response = get(source + '/config.json')
    config_bytes = config_response.content
    cfg = config_response.json()
    assert cfg['model_name'] == 'google/gemma-3-4b-it'
    assert cfg['width'] == 16384 and cfg['architecture'] == 'jump_relu'
    assert cfg['affine_connection'] is False and cfg['type'] == 'transcoder'
    assert cfg['hf_hook_point_in'] == f'model.layers.{layer}.pre_feedforward_layernorm.output'
    assert cfg['hf_hook_point_out'] == f'model.layers.{layer}.post_feedforward_layernorm.output'
    assert isinstance(cfg['l0'], (int, float)) and cfg['l0'] > 0
    assert param['size'] == param['lfs']['size'] == PARAM_BYTES
    expected = param['lfs']['oid']
    assert len(expected) == 64 and all(ch in '0123456789abcdef' for ch in expected)
    folder = CACHE / name
    config_path = folder / 'config.json'
    manifest_path = folder / 'upstream_manifest.json'
    if config_path.exists():
        assert config_path.read_bytes() == config_bytes, 'Previously pinned config changed'
    else:
        atomic(config_path, config_bytes)
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == tree, 'Previously pinned upstream manifest changed'
    else:
        dump(manifest_path, tree)
    return dict(layer=layer, asset_name=name, repo=REPO, revision=REV, family=FAMILY,
                params_path=str(folder/'params.safetensors'), params_sha256=expected,
                params_bytes=param['size'], config_path=str(config_path), config_sha256=sha(config_path),
                upstream_manifest_path=str(manifest_path), upstream_manifest_sha256=sha(manifest_path),
                hf_hook_point_in=cfg['hf_hook_point_in'], hf_hook_point_out=cfg['hf_hook_point_out'],
                width=cfg['width'], l0=cfg['l0'], architecture=cfg['architecture'],
                affine_connection=False, type='transcoder', source_params_url=source+'/params.safetensors',
                source_config_url=source+'/config.json', source_tree_url=tree_url,
                reused_from=None, complete=False)


def check_header(path):
    with Path(path).open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        assert n < 1 << 20
        header = json.loads(f.read(n))
    tensor = {k: v for k,v in header.items() if k != '__metadata__'}
    expected = {'w_enc':[2560,16384], 'w_dec':[16384,2560], 'b_enc':[16384],
                'b_dec':[2560], 'threshold':[16384]}
    assert set(tensor) == set(expected)
    assert all(tensor[k]['shape'] == shape and tensor[k]['dtype'] == 'F32' for k,shape in expected.items())
    return {k: {'dtype': tensor[k]['dtype'], 'shape': tensor[k]['shape']} for k in expected}


def download(item, range_workers):
    path = Path(item['params_path'])
    if path.exists():
        assert path.stat().st_size == item['params_bytes'] and sha(path) == item['params_sha256']
        return item | {'complete':True, 'tensor_header':check_header(path)}
    # Retrieve the signed public storage location without printing it or reading the full object.
    for attempt in range(4):
        try:
            response = requests.get(item['source_params_url'], allow_redirects=False, stream=True, timeout=45)
            response.raise_for_status()
            url = response.headers.get('Location', item['source_params_url'])
            response.close()
            break
        except requests.RequestException as exc:
            print('redirect_retry', item['layer'], attempt + 1, type(exc).__name__, flush=True)
            if attempt == 3:
                raise RuntimeError(f'Layer {item["layer"]} public storage redirect unavailable') from None
            time.sleep(1 + attempt)
    parts = path.parent / '.ranges'
    parts.mkdir(exist_ok=True)
    total = item['params_bytes']

    def fetch(start):
        end = min(total, start + CHUNK) - 1
        part = parts / str(start)
        if part.exists() and part.stat().st_size == end - start + 1:
            return
        for attempt in range(4):
            try:
                session = requests.Session()
                session.trust_env = False
                with session.get(url, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=90) as r:
                    assert r.status_code == 206 and r.headers.get('Content-Range') == f'bytes {start}-{end}/{total}'
                    temporary = part.with_suffix('.tmp')
                    with temporary.open('wb') as f:
                        for chunk in r.iter_content(1 << 20):
                            if chunk:
                                f.write(chunk)
                assert temporary.stat().st_size == end - start + 1
                temporary.replace(part)
                return
            except (requests.RequestException, AssertionError, OSError) as e:
                print('range_retry', item['layer'], start, attempt + 1, type(e).__name__, flush=True)
                if attempt == 3:
                    raise RuntimeError(f'Layer {item["layer"]} range download failed; signed URL omitted') from None
                time.sleep(1 + attempt)
            finally:
                session.close()
    starts = list(range(0,total,CHUNK))
    with ThreadPoolExecutor(max_workers=range_workers) as pool:
        list(pool.map(fetch, starts))
    assembled = path.with_suffix('.assembled')
    with assembled.open('wb') as out:
        for start in starts:
            with (parts / str(start)).open('rb') as source:
                for chunk in iter(lambda: source.read(1 << 20), b''):
                    out.write(chunk)
    assert assembled.stat().st_size == total and sha(assembled) == item['params_sha256'], 'Downloaded LFS SHA256 mismatch'
    header = check_header(assembled)
    assembled.replace(path)
    for start in starts:
        (parts / str(start)).unlink()
    parts.rmdir()
    return item | {'complete':True, 'tensor_header':header}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse and verify previously pinned metadata without new API requests')
    parser.add_argument('--file-workers', type=int, default=4)
    parser.add_argument('--range-workers', type=int, default=8)
    args = parser.parse_args()
    assert 1 <= args.file_workers <= 8 and 1 <= args.range_workers <= 16
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.resume:
        previous = json.loads((OUT/'assets.json').read_text())
        assert previous['repo'] == REPO and previous['revision'] == REV and previous['family'] == FAMILY
        items = previous['layers']
        for item in items:
            name = f'layer_{item["layer"]}_width_16k_l0_big'
            assert item['asset_name'] == name and Path(item['params_path']) == CACHE/name/'params.safetensors'
            assert Path(item['config_path']) == CACHE/name/'config.json'
            assert sha(item['config_path']) == item['config_sha256']
            assert sha(item['upstream_manifest_path']) == item['upstream_manifest_sha256']
            manifest = json.loads(Path(item['upstream_manifest_path']).read_text())
            param = next(x for x in manifest if x['path'].endswith('/params.safetensors'))
            assert param['lfs']['oid'] == item['params_sha256'] and param['size'] == item['params_bytes'] == PARAM_BYTES
            cfg = json.loads(Path(item['config_path']).read_text())
            assert cfg['width'] == 16384 and cfg['affine_connection'] is False and cfg['architecture'] == 'jump_relu'
            assert cfg['l0'] == item['l0'] and cfg['hf_hook_point_in'] == item['hf_hook_point_in'] and cfg['hf_hook_point_out'] == item['hf_hook_point_out']
    else:
        with ThreadPoolExecutor(max_workers=8) as pool:
            items = list(pool.map(metadata, range(34)))
    assert [item['layer'] for item in items] == list(range(34))
    # Historical layer17 belongs to `transcoder`, not the independently trained `transcoder_all` suite.
    old17 = ROOT/'experiment/cache/v163/layer_17_width_16k_l0_big/params.safetensors'
    old_sha = sha(old17) if old17.exists() else None
    assert old_sha != items[17]['params_sha256'], 'Revisit provenance: expected independently trained all-layer suite'
    report = dict(schema=1, complete=False, model='gemma-3-4b-it', repo=REPO, revision=REV,
                  family=FAMILY, variant='width_16k_l0_big', width=16384, architecture='jump_relu',
                  affine_connection=False, n_layers=34, layers=items,
                  official_l0_tier='big', l0_is_layer_dependent=True,
                  l0_by_layer={str(x['layer']):x['l0'] for x in items},
                  total_params_bytes=sum(x['params_bytes'] for x in items),
                  historical_layer17_not_reused=dict(path=str(old17),sha256=old_sha,
                      all_layer_sha256=items[17]['params_sha256'],reason='Distinct official TC training run and nominal L0; all34 use transcoder_all'),
                  threshold_policy='Preserve official parameters and thresholds unchanged; no forced fixed sparsity',
                  downloader_code_path=str(Path(__file__).resolve()),downloader_code_sha256=sha(__file__))
    dump(OUT/'assets.json',report)
    print('METADATA_COMPLETE',json.dumps({'layers':34,'l0_by_layer':report['l0_by_layer'],'bytes':report['total_params_bytes']}),flush=True)
    if args.metadata_only:
        return
    with ThreadPoolExecutor(max_workers=args.file_workers) as pool:
        futures = {pool.submit(download,item,args.range_workers):item['layer'] for item in items}
        for future in as_completed(futures):
            result = future.result()
            report['layers'][result['layer']] = result
            dump(OUT/'assets.json',report)
            print('ASSET_COMPLETE',result['layer'],'count',sum(x['complete'] for x in report['layers']),'/34',flush=True)
    assert all(x['complete'] for x in report['layers'])
    for x in report['layers']:
        assert sha(x['config_path']) == x['config_sha256'] and sha(x['params_path']) == x['params_sha256']
    report['complete'] = True
    dump(OUT/'assets.json',report)
    print('ALL_ASSETS_COMPLETE',str(OUT/'assets.json'),sha(OUT/'assets.json'),flush=True)


if __name__ == '__main__':
    main()
