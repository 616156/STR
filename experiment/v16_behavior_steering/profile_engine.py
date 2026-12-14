"""Synthetic throughput measurements, never counted as behavioral test results."""
from model import *
import argparse

p = argparse.ArgumentParser()
p.add_argument('--student', action='store_true')
p.add_argument('--batch', type=int, default=8)
a = p.parse_args()
setup()
t, m, pair = load(a.student)
c = Controller(m, pair.tc if pair else None, space='Z' if pair else 'T',
               indices=torch.arange(256) if pair else None)
c.vector = torch.zeros(256 if pair else m.config.text_config.hidden_size, device='cuda')
profile_name = f'profile_{"S" if a.student else "T"}_b{a.batch}.json'
result = {'kind': 'synthetic_throughput_not_behavior_evaluation', 'student': a.student,
          'gpu': torch.cuda.get_device_name(), 'gpu_index': os.environ['CUDA_VISIBLE_DEVICES'],
          'torch': torch.__version__, 'measurements': []}
fixture = {'id': 'profile', 'stem': 'What is two plus two?',
           'options': {'A': '4', 'B': '5'}, 'positive': 'A', 'negative': 'B'}

def measure(name, fn, **metadata):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    r = {'name': name, 'seconds': time.perf_counter() - start,
         'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30, **metadata}
    result['measurements'].append(r)
    log(r)
    dump(OUT / profile_name, result)
    return out

with torch.no_grad():
    mcq_batch(t, m, c, [fixture])
    measure('mcq_8_original_questions_32_sequences', lambda: mcq_batch(t, m, c, [fixture] * 8),
            original_questions=8, model_sequences=32, includes_two_option_orders=True)

v = torch.nn.Parameter(c.vector.clone())
c.vector = v
def backward():
    v.grad = None
    loss = -torch.nn.functional.logsigmoid(mcq_batch(t, m, c, [fixture] * 8)).mean()
    loss.backward()
    return loss.detach()
measure('ssv_forward_backward_8_original_questions', backward, original_questions=8, model_sequences=32)
c.vector = v.detach()
for cap in [512, 2048]:
    ids, att = pad(t, [chat(t, f'Write a detailed, numbered explanation of elementary arithmetic. Example {i}.') for i in range(a.batch)])
    c.reset_generation()
    with torch.no_grad():
        ys = measure(f'forced_length_generation_{cap}',
            lambda: m.generate(input_ids=ids, attention_mask=att, min_new_tokens=cap,
                               max_new_tokens=cap, do_sample=False, pad_token_id=t.pad_token_id),
            sequences=a.batch, new_tokens_per_sequence=cap, forced_length_for_profile_only=True)
    result['measurements'][-1]['actual_generated_tokens'] = int(ys.shape[0] * (ys.shape[1] - ids.shape[1]))
    dump(OUT / profile_name, result)
result['completed'] = True
dump(OUT / profile_name, result)
