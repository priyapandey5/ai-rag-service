"""
Domain-adaptation LoRA fine-tuning pipeline (PyTorch + Hugging Face PEFT + 4-bit quantisation).
Run on a CUDA GPU (e.g., Colab/Kaggle T4):
    pip install transformers peft trl bitsandbytes datasets accelerate
    python training/finetune_lora.py
"""
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = "artifacts/lora-rag-adapter"

def load_sample_dataset() -> Dataset:
    samples = [
        {
            "text": "### Instruction:\nAnswer using context and cite chunk IDs.\n"
                    "### Context:\n[doc_vllm_c0] vLLM uses PagedAttention for KV cache management.\n"
                    "### Response:\nvLLM manages KV cache memory using PagedAttention [doc_vllm_c0]."
        },
        {
            "text": "### Instruction:\nAnswer using context and cite chunk IDs.\n"
                    "### Context:\n[doc_rag_c0] RRF fuses dense Chroma results with SQLite FTS5 BM25.\n"
                    "### Response:\nReciprocal Rank Fusion merges Chroma vector results and SQLite FTS5 BM25 results [doc_rag_c0]."
        },
    ]
    return Dataset.from_list(samples)

def main():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=load_sample_dataset(),
        args=training_args,
        processing_class=tokenizer,
    )
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()