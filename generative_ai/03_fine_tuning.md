# GenAI — Fine-tuning

---

## Q1: When should you fine-tune an LLM?

> 🟡 Medium — the most common GenAI strategy question

**Fine-tune when:**
1. You need a **consistent output format** GPT-4 can't maintain via prompting alone
2. Your domain has **specialised vocabulary** not well-represented in training data
3. You need to **reduce prompt length** (bake few-shot examples into weights)
4. **Latency/cost constraints** — a fine-tuned 7B model can outperform GPT-4 on narrow tasks at 100x lower cost
5. **Data privacy** — can't send proprietary data to OpenAI APIs → self-host fine-tuned model

**Don't fine-tune when:**
- You just need the model to know new facts → use RAG
- You haven't exhausted prompt engineering
- You don't have at least 100-1000 high-quality labelled examples
- The task changes frequently → maintain RAG index instead

---

## Q2: What is LoRA? How is it different from full fine-tuning?

> 🔴 Hard — expected for senior GenAI roles

**Full fine-tuning:** Update all model weights. A 7B model has 7 billion parameters. Training requires massive GPU memory and is expensive.

**LoRA (Low-Rank Adaptation):**

```
Original weight matrix W (frozen)
Add: ΔW = B × A   where B (d × r), A (r × d), r << d

Forward pass: output = (W + B×A) × input
Only A and B are trained — r × (d_in + d_out) parameters
vs d_in × d_out for full fine-tuning

Example: d=4096, r=8 → LoRA uses 8×(4096+4096) = 65,536 params
vs full layer: 4096×4096 = 16,777,216 params → 256x fewer!
```

```python
from peft import LoraConfig, get_peft_model, TaskType

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                    # rank — higher r = more capacity, more params
    lora_alpha=32,          # scaling factor (usually 2x–4x r)
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"]  # which attention matrices to adapt
)

model = get_peft_model(base_model, config)
model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.06%
```

**QLoRA (Quantised LoRA):** Quantise base model to 4-bit (saves GPU memory), apply LoRA adapters in float16. Enables fine-tuning 70B models on a single A100.

---

## Q3: What data do you need for fine-tuning?

> 🟡 Medium

**Format (instruction fine-tuning):**
```json
[
  {
    "instruction": "Classify the sentiment of this text",
    "input": "The delivery was late but the product works fine",
    "output": "Neutral"
  },
  {
    "instruction": "Summarise the following into 2 sentences",
    "input": "...(long document)...",
    "output": "...(summary)..."
  }
]
```

**Data quality > quantity:**
- 100 high-quality examples often beats 10,000 noisy ones
- Check for label consistency, format consistency
- Always have a held-out eval set (~10-20%)
- Data should match the EXACT format the model will see in production

**Synthetic data generation:**
```python
# Use GPT-4 to generate training data for a smaller model
# Common technique for specialised tasks
prompt = """Generate 10 examples of customer support emails with 
intent labels (billing, technical, complaint, inquiry).
Format: {"text": "...", "intent": "..."}"""
```

---

## Q4: Walk me through fine-tuning a Llama 3 model.

> 🔴 Hard

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig
from datasets import load_dataset

# 1. Load model in 4-bit (QLoRA)
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B",
    quantization_config=bnb_config,
    device_map="auto"
)

# 2. Tokeniser
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
tokenizer.pad_token = tokenizer.eos_token

# 3. LoRA config
peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM"
)

# 4. Training args
training_args = TrainingArguments(
    output_dir="./llama3-finetuned",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,   # effective batch = 16
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True
)

# 5. Train
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    peft_config=peft_config,
    dataset_text_field="text",
    tokenizer=tokenizer,
    args=training_args,
    max_seq_length=2048
)

trainer.train()
trainer.save_model()   # saves LoRA adapters only
```

---

## Q5: How do you evaluate a fine-tuned model?

> 🟡 Medium

```python
# Task-specific metrics:
# Classification: accuracy, F1, AUC
# Summarisation: ROUGE-L, BERTScore
# Generation quality: human eval, GPT-4 as judge

# GPT-4-as-judge pattern (common in production)
eval_prompt = """You are evaluating a model response.
Reference answer: {reference}
Model answer: {generated}

Rate the model answer on:
1. Accuracy (1-5): Does it contain the same information as the reference?
2. Conciseness (1-5): Is it appropriately brief?
3. Fluency (1-5): Is it natural and well-written?

Return JSON: {"accuracy": X, "conciseness": X, "fluency": X, "reasoning": "..."}"""

# Key concern: reward hacking / sycophancy
# Fine-tuned model may learn to sound confident rather than be correct
# Always evaluate on held-out set with fresh examples
```
