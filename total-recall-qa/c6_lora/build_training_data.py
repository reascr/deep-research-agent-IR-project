# Makes LoRA training data from the validation runs.
# Keeps every search that found a correct document not found before.
# Run from the total-recall-qa folder:  python c6_lora/build_training_data.py
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from c5_task_evaluation.prompts.prompt_templetes import get_multiqa_search_o1_instruction, get_task_instruction_openqa

RUNS = ['run_output/val_wiki1/wikidata_val/generation_deep_research_search_o1/evaluation_results_per_query_metrics.jsonl',
        'run_output/val_ecom/synthetic_ecommerce_val/generation_deep_research_search_o1/evaluation_results_per_query_metrics.jsonl']
ANSWER_KEYS = ['dataset/TRQA/Wiki1/validation/trec_qrels_wiki1_val.txt',
               'dataset/TRQA/E-Commerce/validation/trec_qrels_ecommerce_val.txt']
OUT = 'c6_lora/train.jsonl'

def entity(doc_id):  # 'microphone-1572-0003' -> 'microphone-1572'
    return doc_id.rsplit('-', 1)[0]

# 1.Answer key: question -> correct entities
correct = {}
for f in ANSWER_KEYS:
    for line in open(f):
        qid, _, doc_id, _ = line.split()
        correct.setdefault(qid, set()).add(entity(doc_id))

# 2.Go through every search the agent made, keep the good ones
examples = []
for f in RUNS:
    for line in open(f):
        q = json.loads(line)
        prompt = get_multiqa_search_o1_instruction(20) + get_task_instruction_openqa(q['query'])
        found = set()
        for step in q['reasoning_path']:
            if not step.get('search_query'):
                continue
            hits = {entity(d) for d in step['doc_ids']} & correct[q['qid']]
            if hits - found:  # found something new and correct
                examples.append({'prompt': prompt,
                                 'completion': f"{step['think']}\n<|begin_search_query|>{step['search_query']}<|end_search_query|>"})
            found |= hits
            # add this step to the prompt, like the agent does
            prompt += f"\n{step['think']}\n<|begin_search_query|>{step['search_query']}<|end_search_query|>\n<|begin_search_result|>{step['reason_in_docs']}<|end_search_result|>\n"

# 3.Save
with open(OUT, 'w') as f:
    for ex in examples:
        f.write(json.dumps(ex) + '\n')
print(f'{len(examples)} training examples saved to {OUT}')