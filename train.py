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
    GenerationConfig
)
from datasets import load_dataset
from torch.utils.tensorboard import SummaryWriter

from models.deepseek.modeling_deepseek import DeepseekV3ForCausalLM
from models.deepseek.configuration_deepseek import DeepseekV3Config

# Logging config
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class TextDataset(Dataset):
    def __init__(self, tokenizer, dataset_name, block_size):
        logger.info("⏳ Loading dataset from HuggingFace...")
        start = time.time()
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.dataset = load_dataset(dataset_name, split="train", streaming=True)
        self.data = []
        for example in self.dataset:
            text = example["text"]
            tokenized_text = tokenizer.encode(text)
            for i in range(0, len(tokenized_text) - block_size + 1, block_size):
                self.data.append(tokenized_text[i : i + block_size])
            if len(self.data) > 100_000:
                break
        logger.info(f"✅ Loaded {len(self.data)} training examples in {time.time() - start:.2f}s.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return torch.tensor(self.data[i], dtype=torch.long)

def save_model(model, tokenizer, output_dir, step, optimizer, scheduler, best_loss, generation_config, is_best=False):
    logger.info(f"💾 Saving model checkpoint at step {step} to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    generation_config.save_pretrained(output_dir)
    state = {
        'step': step,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_loss': best_loss
    }
    torch.save(state, os.path.join(output_dir, 'training_state.pt'))
    if is_best:
        best_model_dir = os.path.join(os.path.dirname(output_dir), 'best_model')
        if os.path.exists(best_model_dir):
            os.unlink(best_model_dir)
        os.symlink(os.path.basename(output_dir), best_model_dir)
    logger.info("✅ Checkpoint saved.")

def train(args):
    logger.info("🚀 Initializing training...")
    set_seed(args.seed)
    
    logger.info("🔤 Loading tokenizer...")
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    logger.info(f"✅ Tokenizer loaded in {time.time() - start:.2f}s.")
    
    logger.info("🧠 Initializing model...")
    start = time.time()
    config = DeepseekV3Config(
        vocab_size=50257,
        hidden_size=2048,
        num_hidden_layers=16,
        num_attention_heads=16,
        intermediate_size=5120,
        max_position_embeddings=2048,
        use_cache=False  # Disable caching to save memory
    )
    model = DeepseekV3ForCausalLM(config)
    
    # Enable gradient checkpointing after model initialization
    model.gradient_checkpointing_enable()
    
    generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id or 0,
        eos_token_id=tokenizer.eos_token_id or 1,
        pad_token_id=tokenizer.pad_token_id or 0,
        max_length=2048,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.1,
        num_beams=1,
        early_stopping=True
    )
    model.generation_config = generation_config
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🖥️ Using device: {device}")
    model.to(device, dtype=torch.float16)
    
    logger.info("📦 Preparing dataset and dataloader...")
    start = time.time()
    train_dataset = TextDataset(tokenizer, args.train_file, args.block_size)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    logger.info(f"✅ DataLoader ready in {time.time() - start:.2f}s.")
    
    logger.info("🔧 Setting up optimizer and scheduler...")
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    num_training_steps = len(train_dataloader) * args.num_epochs
    scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "runs"))
    model.train()
    scaler = torch.cuda.amp.GradScaler()
    global_step = 0
    best_loss = float("inf")
    
    logger.info("🏁 Starting training loop...")
    for epoch in range(args.num_epochs):
        logger.info(f"📚 Epoch {epoch + 1}/{args.num_epochs} started.")
        epoch_start = time.time()
        total_loss = 0
        
        for step, batch in enumerate(train_dataloader):
            batch_start = time.time()
            logger.debug(f"⚙️ Processing batch {step + 1}...")
            batch = batch.to(device)
            
            with torch.cuda.amp.autocast():
                outputs = model(batch, labels=batch)
                loss = outputs.loss
            
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()
            
            total_loss += loss.item()
            
            if (step + 1) % args.logging_steps == 0:
                avg_loss = total_loss / args.logging_steps
                logger.info(f"📉 Epoch {epoch+1} | Step {step+1} | Loss: {avg_loss:.4f} | Batch Time: {time.time() - batch_start:.2f}s")
                writer.add_scalar("Loss/train", avg_loss, global_step)
                total_loss = 0
            
            global_step += 1
            
            # Clear cache periodically to prevent memory issues
            if step % 10 == 0:
                torch.cuda.empty_cache()
        
        logger.info(f"✅ Epoch {epoch + 1} completed in {time.time() - epoch_start:.2f}s.")
        save_model(model, tokenizer, args.output_dir, global_step, optimizer, scheduler, best_loss, generation_config)
    
    writer.close()
    logger.info("🎉 Training finished. TensorBoard writer closed.")
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--tokenizer_name", type=str, default="deepseek-ai/deepseek-llm-7b-base")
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
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("📂 Output directory created. Starting training...")
    train(args)

if __name__ == "__main__":
    main()
