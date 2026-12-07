# Train a LoRA adapter on the good search examples.
# Run from the total-recall-qa folder: python c6_lora/train_lora.py

import json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

import trl.kernels.chunked_logprob
trl.kernels.chunked_logprob._MM_OUT_DTYPE = False

model_name = "Qwen/Qwen2.5-7B-Instruct"
data_file = "c6_lora/train.jsonl"
output_folder = "c6_lora/adapter"


# 1: load the training examples
examples = []
for line in open(data_file):
    row = json.loads(line)
    example = {
        "prompt": [{"role": "user", "content": row["prompt"]}],
        "completion": [{"role": "assistant", "content": row["completion"]}],
    }
    examples.append(example)

dataset = Dataset.from_list(examples)
print("Number of examples:", len(dataset))


# 2: load Qwen in 4-bit (so it fits on one GPU)
if torch.cuda.is_bf16_supported():
    compute_type = torch.bfloat16
else:
    compute_type = torch.float16

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_type,
)

model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant_config, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_name)


# 3: settings for the LoRA adapter
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)


# 4: training settings
training_config = SFTConfig(
    output_dir=output_folder,
    num_train_epochs=3,
    learning_rate=2e-4,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    max_length=2560,
    gradient_checkpointing=True,
    bf16=(compute_type == torch.bfloat16),
    fp16=(compute_type == torch.float16),
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    seed=42,
)


# 5: train and save
trainer = SFTTrainer(
    model=model,
    args=training_config,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)
trainer.train()
trainer.save_model(output_folder)
print("Adapter saved to", output_folder)