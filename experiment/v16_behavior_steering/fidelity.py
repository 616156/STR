from model import *
setup()
t, m, _ = load(False)
pair = Pair(m, 1)
generic = torch.load(OUT / 'data/generic_dev.pt', weights_only=True)
assert generic.numel() == 32768
special = torch.tensor(t.all_special_ids, device='cuda')
total = {'kl': 0.0, 'teacher_nll': 0.0, 'student_nll': 0.0, 'top1_disagreement': 0.0}
n = 0
start = time.time()
with torch.inference_mode():
    for off in range(0, len(generic), 2):
        ids = generic[off:off + 2].long().cuda()
        mask = ~torch.isin(ids[:, 1:], special)
        with pair.use(False):
            tl = m(input_ids=ids, use_cache=False).logits[:, :-1].float()
        with pair.use(True):
            sl = m(input_ids=ids, use_cache=False).logits[:, :-1].float()
        lp = tl.log_softmax(-1)
        lq = sl.log_softmax(-1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        tn = -lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
        sn = -lq.gather(-1, ids[:, 1:, None]).squeeze(-1)
        dis = (tl.argmax(-1) != sl.argmax(-1)).float()
        for name, value in [('kl', kl), ('teacher_nll', tn), ('student_nll', sn), ('top1_disagreement', dis)]:
            total[name] += float(value[mask].sum())
        n += int(mask.sum())
result = {name: value / n for name, value in total.items()} | {'valid_predicted_content_tokens': n, 'packed_input_tokens': 32768, 'seconds': time.time() - start, 'generic_sha256': sha(OUT / 'data/generic_dev.pt'), 'teacher_error_addback': False, 'old_005_threshold_passed_now': total['kl'] / n <= 0.05, 'layer': 17, 'only_auxiliary_not_behavior_result': True}
dump(OUT / 'fidelity.json', result)
log(result)
