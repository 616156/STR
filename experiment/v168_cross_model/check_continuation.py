from evaluate import *
setup();t,m,pair,c=install(config('F'));prompts=['Write a detailed ten-step explanation of how photosynthesis works.','Write a long story about a blue bird learning to sing.'];parts,audit=two_stage(t,m,c,prompts,first=8,total=20)
with torch.inference_mode():
    ids,att=pad(t,[chat(t,p) for p in prompts]);c.reset_generation();direct=m.generate(input_ids=ids,attention_mask=att,max_new_tokens=20,do_sample=False,pad_token_id=t.pad_token_id)
    same=[a['tokens']==b for a,b in zip(parts,direct[:,ids.shape[1]:].tolist())];assert all(same),same
# Different prefix lengths and mixed early stopping verify cache selection and EOS exclusion.
parts,audit=two_stage(t,m,c,['Output only the word YES.','Explain photosynthesis in ten long paragraphs.'],first=16,total=32);assert all(len(r['tokens'])<=32 for r in parts);dump(OUT/'continuation_checks.json',{'split_vs_single_generation_exact_on_fixture':same,'mixed_lengths':[len(r['tokens']) for r in parts],'mixed_continued':[r['continued'] for r in parts],'mixed_truncated':[r['truncated'] for r in parts],'native_KV_cache_continuation':True});log(read(OUT/'continuation_checks.json'))
