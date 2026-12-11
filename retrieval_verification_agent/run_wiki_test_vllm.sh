#!/bin/bash
#SBATCH --job-name=wiki-test-vllm
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --qos=csedu-normal
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --output=wiki_test_vllm_%j.log

set -e

PROJECT=/vol/csedu-nobackup/course/I00041_informationretrieval/users/lolamiranda/project/deep-research-agent-IR-project
REPO="$PROJECT/total-recall-qa"

cd "$PROJECT"

export HF_HOME="$PROJECT/data/hf_cache"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT:$REPO:${PYTHONPATH:-}"

export TMPDIR=$(mktemp -d "/tmp/vllm_${USER}_${SLURM_JOB_ID}_XXXXXX")
chmod 700 "$TMPDIR"

PORT=8000
export VLLM_BASE_URL="http://127.0.0.1:$PORT/v1"

INPUT="$PROJECT/llm_verification_agent/data/wiki1_validation.jsonl"

BASELINE="$REPO/run_output/search_o1_wiki1_smoke/wikidata_test/generation_deep_research_search_o1/evaluation_results_per_query_metrics.jsonl"

OUTPUT="$PROJECT/retrieval_verification_agent/results/wiki1_test_v3.2_vllm"

INDEX="$REPO/data/wiki/full_index"
CORPUS="$REPO/data/wiki/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
QRELS="$REPO/dataset/TRQA/Wiki1/test/trec_qrels_wiki1_test.txt"

DATASET="$OUTPUT/queries.jsonl"

mkdir -p "$OUTPUT"

# ==================================================
# CLEANUP
# ==================================================

SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ]; then
        echo "=== Stopping vLLM server ==="
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi

    rm -rf -- "$TMPDIR"
}

trap cleanup EXIT

# ==================================================
# 1. PREPARE HELD-OUT TEST DATASET
# ==================================================

source "$PROJECT/.venv312/bin/activate"

echo "=== Preparing Wiki1 held-out test dataset ==="

python - "$BASELINE" "$INPUT" "$DATASET" <<'PY'
import sys
import json

baseline_path, validation_path, destination = sys.argv[1:4]

with open(baseline_path, encoding="utf-8") as f:
    baseline = [json.loads(line) for line in f if line.strip()]

with open(validation_path, encoding="utf-8") as f:
    validation = [json.loads(line) for line in f if line.strip()]

validation_ids = {str(row["qid"]) for row in validation}
baseline_ids = {str(row["qid"]) for row in baseline}

assert len(baseline) == 169
assert len(baseline_ids) == 169

assert len(validation) == 30
assert len(validation_ids) == 30

assert validation_ids.issubset(baseline_ids)

test = [
    row for row in baseline
    if str(row["qid"]) not in validation_ids
]

test_ids = {str(row["qid"]) for row in test}

assert len(test) == 139
assert len(test_ids) == 139
assert not test_ids.intersection(validation_ids)

with open(destination, "w", encoding="utf-8") as f:
    for row in test:

        item = {
            "qid": row["qid"],
            "question": row["query"],
            "answer": row["gt_answer"]
        }

        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Original test queries: {len(baseline)}")
print(f"Excluded development queries: {len(validation)}")
print(f"Held-out test queries: {len(test)}")
print("No overlap between development and test")
PY

deactivate

# ==================================================
# 2. START VLLM SERVER
# ==================================================

echo "=== Starting vLLM server ==="

source "$PROJECT/.venv_vllm/bin/activate"

nvidia-smi
vllm --version

vllm serve Qwen/Qwen2.5-7B-Instruct \
    --host 127.0.0.1 \
    --port "$PORT" \
    --tensor-parallel-size 2 \
    --dtype float16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --max-num-seqs 1 \
    --enforce-eager \
    --download-dir "$HF_HOME/hub" \
    --seed 42 \
    > "$OUTPUT/vllm_server_${SLURM_JOB_ID}.log" 2>&1 &

SERVER_PID=$!

# ==================================================
# 3. WAIT UNTIL SERVER IS READY
# ==================================================

echo "=== Waiting for vLLM server ==="

READY=0

for i in $(seq 1 240); do

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: vLLM server terminated."
        tail -n 100 "$OUTPUT/vllm_server_${SLURM_JOB_ID}.log"
        exit 1
    fi

    if curl -fs --max-time 5 \
        "http://127.0.0.1:$PORT/health" > /dev/null; then

        READY=1
        break
    fi

    sleep 10
done

if [ "$READY" -ne 1 ]; then
    echo "ERROR: vLLM server did not become ready."
    tail -n 100 "$OUTPUT/vllm_server_${SLURM_JOB_ID}.log"
    exit 1
fi

echo "=== vLLM server ready ==="

# ==================================================
# 4. ACTIVATE ORIGINAL PROJECT ENVIRONMENT
# ==================================================

deactivate
source "$PROJECT/.venv312/bin/activate"

cd "$REPO"

# ==================================================
# 5. TEST INFERENCE
# ==================================================

python - <<'PY'
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ["VLLM_BASE_URL"],
    api_key="EMPTY",
    timeout=300
)

response = client.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    prompt="The capital of France is",
    max_tokens=20,
    temperature=0,
    extra_body={"return_token_ids": True}
)

choice = response.choices[0]

print("Test response:", choice.text)

assert getattr(choice, "token_ids", None), \
    "vLLM did not return token IDs."

print("vLLM inference test successful")

print("Finish reason:", choice.finish_reason)
print("Generated token IDs:", choice.token_ids)
print("Last token:", choice.token_ids[-1])

if choice.finish_reason == "stop":

    if choice.token_ids[-1] in [151645, 151643]:
        print("EOS detection OK")
    else:
        print("WARNING: EOS token not present in returned token IDs")

else:
    print("EOS test inconclusive: generation did not stop naturally")
PY

# ==================================================
# 6. RUN WIKI1 TEST EVALUATION
# ==================================================

echo "=== Starting Wiki1 V3.2 test evaluation with vLLM ==="

python c5_task_evaluation/run_evalution.py \
    --pipeline generation \
    --dataset wikidata \
    --subset test \
    --dataset_file "$DATASET" \
    --qrel_file "$QRELS" \
    --model Qwen/Qwen2.5-7B-Instruct \
    --backend vllm \
    --generation_method deep_research \
    --deep_research_model search_o1 \
    --retriever spladepp \
    --index_dir "$INDEX" \
    --corpus_path "$CORPUS" \
    --retrieval_topk 3 \
    --retrieval_eval_ks 3 10 100 1000 \
    --devices 0 \
    --num_workers 1 \
    --max_iter 20 \
    --seed 42 \
    --retrieval_verification \
    --max_corrective_searches 3 \
    --output_dir "$OUTPUT" \
    --limit 139

# ==================================================
# 7. CHECK FINAL RESULTS
# ==================================================

python - "$OUTPUT/evaluation_results_per_query_metrics.jsonl" "$DATASET" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    results = [json.loads(line) for line in f if line.strip()]

with open(sys.argv[2], encoding="utf-8") as f:
    expected = [json.loads(line) for line in f if line.strip()]

assert len(results) == 139, \
    f"Incomplete evaluation: {len(results)}/139"

assert len(expected) == 139

result_ids = {str(r["qid"]) for r in results}
expected_ids = {str(r["qid"]) for r in expected}

assert len(result_ids) == 139
assert result_ids == expected_ids

print("All 139 test queries completed successfully")
PY

echo "=== Wiki1 test evaluation completed ==="