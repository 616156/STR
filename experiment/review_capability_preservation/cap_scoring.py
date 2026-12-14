from cap_common import *
import sys,re,decimal,importlib.util,random
sys.path.insert(0,str(BASE/'deps'));sys.path.insert(0,str(BASE/'sources'))
os.environ['NLTK_DATA']=str(BASE/'nltk_data')
NUM=r'[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)'
spec=importlib.util.spec_from_file_location('official_gsm',BASE/'sources/grade_school_math/dataset.py');gsm=importlib.util.module_from_spec(spec);spec.loader.exec_module(gsm)
def gsm_score(text,r):
 pred=gsm.extract_answer(text);gold=gsm.extract_answer(r['gold_answer']);hits=re.findall(r'####\s*('+NUM+r')',text);fallback=re.findall(NUM,text);aux=hits[-1] if hits else fallback[-1] if fallback else None
 try:ok=aux is not None and decimal.Decimal(aux.replace(',',''))==decimal.Decimal(gold)
 except decimal.InvalidOperation:ok=False
 return {'correct':gsm.is_correct(text,{'answer':r['gold_answer']}),'prediction':pred,'gold':gold,'parse_failed':pred==gsm.INVALID_ANS,'auxiliary_prediction':aux,'auxiliary_correct':bool(ok),'auxiliary_parse_failed':aux is None}
def ifeval_score(text,r):
 from langdetect import DetectorFactory
 DetectorFactory.seed=0
 from instruction_following_eval import evaluation_lib as lib
 inp=lib.InputExample(key=r['key'],instruction_id_list=r['instruction_id_list'],prompt=r['prompt'],kwargs=r['kwargs']);random.seed(20260926+r['key']);mapping={r['prompt']:text}
 strict=lib.test_instruction_following_strict(inp,mapping);loose=lib.test_instruction_following_loose(inp,mapping)
 return {'correct':bool(strict.follow_all_instructions),'strict_prompt_correct':bool(strict.follow_all_instructions),'strict_instruction_scores':strict.follow_instruction_list,'loose_prompt_correct':bool(loose.follow_all_instructions),'loose_instruction_scores':loose.follow_instruction_list,'instruction_ids':r['instruction_id_list']}
def engineering_checks():
 samples=[('reason 2 + 3 = 5\n#### 5','5',True,True),('Final answer: 5','5',False,True),('#### 1,234','1234',True,True),('#### 5.0','5',False,True),('#### 4\n#### 5','5',False,True),('no numeric answer','5',False,False),('Answer is -0.5','-0.5',False,True)]
 for text,gold,strict,aux in samples:
  v=gsm_score(text,{'gold_answer':'#### '+gold});assert v['correct']==strict and v['auxiliary_correct']==aux,(text,v)
 r={'key':0,'prompt':'Write at least two words.','instruction_id_list':['length_constraints:number_words'],'kwargs':[{'num_words':2,'relation':'at least'}]};assert ifeval_score('Hello world.',r)['correct'];assert not ifeval_score('',r)['correct']
 return {'pass':True,'gsm_independent_cases':len(samples),'ifeval_independent_cases':2,'langdetect_seed':0}
if __name__=='__main__':print(engineering_checks())
