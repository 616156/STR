"""CPU-only synthetic checks of native Qwen nonthinking completion boundaries."""
from core import *
from model import completion_tokens

def main():
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    prompts=['Choose blue.','Choose one option.\n(A) Blue\n(B) Green','A short question?','Unicode example: café.','Line one\n\nLine two']
    checks=[]
    for prompt in prompts:
        for answer in ['(A)','(H)']:
            native=tokenizer.apply_chat_template([{'role':'user','content':prompt},{'role':'assistant','content':answer}],tokenize=True,add_generation_prompt=False,enable_thinking=False,return_dict=False)
            explicit=chat(tokenizer,prompt,answer);prefix=chat(tokenizer,prompt)
            assert native==explicit,'Native completed template differs from exact nonthinking generation prefix'
            sequence,start,end=completion_tokens(tokenizer,prompt,answer)
            assert sequence[:start]==prefix and sequence[start:end]==tokenizer.encode(answer,add_special_tokens=False)
            assert tokenizer.decode(prefix).endswith('<think>\n\n</think>\n\n')
            checks.append({'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'answer':answer,'prefix_tokens':len(prefix),'answer_tokens':sequence[start:end],'native_completed_equal':True})
    result={'passed':True,'synthetic_only':True,'n_checks':len(checks),'enable_thinking':False,'native_generation_and_completed_template_identical':True,'checks':checks,'tokenizer_config_sha256':sha(MODEL/'tokenizer_config.json'),'model_config_sha256':sha(MODEL/'config.json'),'model_source_sha256':sha(Path(__file__).parent/'model.py')}
    dump(OUT/'audits/tokenizer_preflight.json',result);log(result)

if __name__=='__main__':main()
