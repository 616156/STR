from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--confirm',action='store_true');a=p.parse_args();folder=OUT/'audit';prior=OUT/'audit_public_only' if (OUT/'audit_public_only').exists() else ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923/audit'
if not a.confirm:
 candidates=rows(folder/'semantic_candidates.jsonl');original=ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923/audit';old={r['id']:r for directory in [original,prior] for f in [directory/'pair_judgments_cached.jsonl']+sorted(directory.glob('pair_judgments_[0-9].jsonl')) for r in rows(f)}
 reused=[old[r['id']] for r in candidates if r['id'] in old];pending=[r for r in candidates if r['id'] not in old];write(folder/'pair_judgments_cached.jsonl',reused);write(folder/'semantic_candidates_pending.jsonl',pending);current={r['id']:r for f in folder.glob('pair_judgments_[0-9].jsonl') for r in rows(f)}
 for shard in range(6):write(folder/f'pair_judgments_{shard}.jsonl',[current[r['id']] for i,r in enumerate(pending) if i%6==shard and r['id'] in current])
 print({'reused':len(reused),'pending':len(pending)})
else:
 primary={r['id']:r for f in [folder/'pair_judgments_cached.jsonl']+sorted(folder.glob('pair_judgments_[0-9].jsonl')) for r in rows(f)};candidates=rows(folder/'semantic_candidates.jsonl');assert set(primary)=={r['id'] for r in candidates}
 negatives=[r for r in candidates if primary[r['id']]['judgment']['same'] is False];random.Random(42).shuffle(negatives);selected={r['id'] for r in negatives[:200]};selected|={i for i,r in primary.items() if r['judgment']['same'] is not False}
 full=[r for r in candidates if r['id'] in selected];write(folder/'pairs_confirmation_input.jsonl',full)
 original=ROOT/'experiment/outputs/v16_behavior_steering/v166_20260923/audit';old={r['id']:r for directory in [original,prior] for f in directory.glob('pair_confirmation_[0-9].jsonl') for r in rows(f)};old.update({r['id']:r for f in folder.glob('pair_confirmation_[0-9].jsonl') for r in rows(f)})
 for shard in range(6):
  dest=folder/f'pair_confirmation_{shard}.jsonl'
  write(dest,[old[r['id']] for k,r in enumerate(full) if k%6==shard and r['id'] in old])
 dump(folder/'pair_confirmation_manifest.json',{'n':len(full),'negative_random_n':min(200,len(negatives)),'seed':42,'rule':'All primary positives/unparseable plus 200 uniformly sampled primary-negative candidate pairs. Known independent judgments reused for identical pairs. Both-true edges define semantic duplicate links.'});print({'secondary_n':len(full),'reused':sum(r['id'] in old for r in full)})
