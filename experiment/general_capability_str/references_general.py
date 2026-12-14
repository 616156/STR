"""Cache T-off hidden states on complete held-out-source answer continuations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE = Path('/home/hnyu/NeuroSep/experiment/outputs/general_capability_str_20261109')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    meta = json.loads((BASE / 'models.json').read_text())[args.model]
    os.environ.update(meta['env'])
    sys.path.insert(0, meta['code'])
    import core as c
    c.setup()
    t, m, _ = c.base_load('T')
    control = c.attach(m, None, 'T')
    eos = m.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    total_start = time.time()
    for split in ['train', 'dev']:
        dest = c.OUT / 'references' / f'B_{split}'
        dest.mkdir(parents=True, exist_ok=True)
        source = c.data(f'general_{split}')
        entries = c.rows(dest / 'index.jsonl') if (dest / 'index.jsonl').exists() else []
        assert [r['item_id'] for r in entries] == [r['id'] for r in source[:len(entries)]]
        for old in entries:
            assert c.sha(Path(old['path'])) == old['sha256']
        lengths = []
        for i, r in enumerate(source):
            pre = c.chat(t, r['prompt'])
            seq = c.chat(t, r['prompt'], r['answer'])
            assert seq[:len(pre)] == pre, f'Assistant prefix mismatch: {r["id"]}'
            tail = seq[len(pre):]
            end = next((j + 1 for j, token in enumerate(tail) if token in eos), None)
            assert end is not None, f'No real chat end token: {r["id"]}'
            seq = pre + tail[:end]
            assert len(seq) <= 4096, (r['id'], len(seq))
            all_pos = list(range(len(pre) - 1, len(seq) - 1))
            # Keep first and last answer regions, then evenly spaced interior positions.
            if len(all_pos) <= 128:
                positions = all_pos
            else:
                interior = c.torch.linspace(16, len(all_pos) - 33, 80).round().long().tolist()
                indices = list(range(16)) + interior + list(range(len(all_pos) - 32, len(all_pos)))
                positions = [all_pos[j] for j in sorted(set(indices))]
            assert len(positions) <= 128 and positions[-1] == len(seq) - 2
            lengths.append({'item_id': r['id'], 'capability': r['capability'], 'prompt_tokens': len(pre), 'response_tokens': len(tail[:end]), 'total_tokens': len(seq), 'kl_positions': len(positions)})
            if i < len(entries):
                continue
            with c.torch.inference_mode():
                ids = c.torch.tensor([seq], dtype=c.torch.long, device='cuda')
                h = c.hidden(m, control, ids, c.torch.ones_like(ids))[0, positions].detach().cpu()
            assert c.torch.isfinite(h).all()
            path = dest / f'{i:04d}.pt'
            c.atomic_torch(path, {'teacher_hidden': h, 'tokens': c.torch.tensor(seq), 'positions': c.torch.tensor(positions)})
            c.append(dest / 'index.jsonl', {'id': r['id'] + ':gold', 'item_id': r['id'], 'path': str(path), 'sha256': c.sha(path), 'n_predictions': len(positions), 'truncated_reference': False, 'capability': r['capability']})
            if i % 50 == 0:
                c.log({'model': args.model, 'split': split, 'cached': i + 1, 'total': len(source), 'seconds': time.time() - total_start})
        c.write(dest / 'lengths.jsonl', lengths)
        c.dump(dest / 'complete.json', {'n_sequences': len(source), 'n_original_requests': len(source), 'teacher': 'T-off', 'reference_policy': 'complete source answer, teacher-forced KL; not supervised cross entropy', 'position_policy': 'up to128: first16, uniformly spaced80 middle, last32; all positions for shorter answers', 'any_truncated': False, 'max_total_tokens': max(r['total_tokens'] for r in lengths), 'max_response_tokens': max(r['response_tokens'] for r in lengths), 'index_sha256': c.sha(dest / 'index.jsonl'), 'data_sha256': c.sha(c.OUT / 'data' / f'general_{split}.jsonl')})
    control.close()

if __name__ == '__main__':
    main()
