import os
import argparse
import logging
import time
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    get_scheduler,
    set_seed,
    GenerationConfig,
    LlamaForCausalLM,
    LlamaConfig,
    AddedToken
)
from datasets import load_dataset
from torch.utils.tensorboard import SummaryWriter

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

class TextDataset(Dataset):
    def __init__(self, tokenizer, dataset_name, block_size):
        logger.info("⏳ Loading dataset...")
        start = time.time()
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.dataset = load_dataset(dataset_name, split="train", streaming=True)
        self.data = []

        for example in self.dataset:
            text = example["text"]
            tokenized = tokenizer.encode(text)
            tokenized = [min(max(t, 0), tokenizer.vocab_size - 1) for t in tokenized]
            for i in range(0, len(tokenized) - block_size + 1, block_size):
                self.data.append(tokenized[i : i + block_size])
            if len(self.data) > 100_000:
                break

        logger.info(f"✅ Loaded {len(self.data)} samples in {time.time() - start:.2f}s")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.long)

def save_model(model, tokenizer, output_dir, step, optimizer, scheduler, best_loss, generation_config, scaler, is_best=False):
    logger.info(f"💾 Saving checkpoint at step {step}...")
    os.makedirs(output_dir, exist_ok=True)

    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    generation_config.save_pretrained(output_dir)
    model_to_save.config.save_pretrained(output_dir)

    torch.save({
        'step': step,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_loss': best_loss,
        'scaler': scaler.state_dict(),
    }, os.path.join(output_dir, 'training_state.pt'))

    if is_best:
        best_dir = os.path.join(os.path.dirname(output_dir), 'best_model')
        os.makedirs(best_dir, exist_ok=True)
        model_to_save.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)

def train(args):
    logger.info("🚀 Starting training...")
    set_seed(args.seed)

    logger.info("📦 Loading tokenizer...")
    # tokenizer = AutoTokenizer.from_pretrained("Xenova/gpt4")
    tokenizer = AutoTokenizer.from_pretrained("Xenova/gpt-4", use_auth_token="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")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size
    print(f"Pad token ID: {pad_token_id}")
    print(f"Vocabulary size: {vocab_size}")

    logger.info("🧠 Initializing model config...")
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=16,
        intermediate_size=2048,
        max_position_embeddings=4096,
        use_cache=False,
        gradient_checkpointing=True,
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=pad_token_id,
        hidden_act="silu",
        initializer_range=0.02,
        head_dim=64,
        pretraining_tp=1,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rope_scaling=None,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
        transformers_version="4.47.0"
    )

    model = LlamaForCausalLM(config)
    model.resize_token_embeddings(len(tokenizer))  # ✅ Fix mismatch between tokenizer and model embeddings
    model.gradient_checkpointing_enable()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    generation_config = GenerationConfig.from_model_config(config)
    generation_config.pad_token_id = tokenizer.pad_token_id
    generation_config.use_cache = False
    generation_config.max_length = config.max_position_embeddings
    model.generation_config = generation_config

    logger.info("🗃️ Preparing dataset...")
    dataset = TextDataset(tokenizer, args.train_file, args.block_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = len(dataloader) * args.num_epochs
    scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=total_steps
    )

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "runs"))
    scaler = torch.cuda.amp.GradScaler()
    global_step = 0
    best_loss = float("inf")
    accumulation_loss = 0.0
    accumulation_count = 0

    for epoch in range(args.num_epochs):
        logger.info(f"📚 Epoch {epoch+1}/{args.num_epochs}")
        model.train()
        epoch_start = time.time()

        for step, batch in enumerate(dataloader):
            batch = batch.to(device)
            if step % args.gradient_accumulation_steps == 0:
                optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(batch, labels=batch)
                loss = outputs.loss
                scaled_loss = loss / args.gradient_accumulation_steps
                scaler.scale(scaled_loss).backward()

            if (step + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            accumulation_loss += loss.item()
            accumulation_count += 1

            if (global_step + 1) % args.logging_steps == 0:
                avg_loss = accumulation_loss / accumulation_count
                logger.info(f"Step {global_step+1} | Loss: {avg_loss:.4f}")
                writer.add_scalar("Loss/train", avg_loss, global_step)
                accumulation_loss = 0.0
                accumulation_count = 0

            global_step += 1

        logger.info(f"✅ Epoch {epoch+1} completed in {time.time() - epoch_start:.2f}s")
        save_model(model, tokenizer, args.output_dir, global_step, optimizer, scheduler, best_loss, generation_config, scaler)

    writer.close()
    logger.info("🏁 Training complete!")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--tokenizer_name", type=str, default="Xenova/gpt4")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    train(args)

if __name__ == "__main__":
    main()
