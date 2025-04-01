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
)
from datasets import load_dataset
from torch.utils.tensorboard import SummaryWriter
from safetensors.torch import save_file
from torch.cuda.amp import GradScaler, autocast

# Set environment variables for memory management
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,full_blocks:True"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"

# Logging config
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class TextDataset(Dataset):
    def __init__(self, tokenizer, dataset_name, block_size):
        logger.info("\u23f3 Loading dataset from HuggingFace...")
        start = time.time()
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.dataset = load_dataset(dataset_name, split="train", streaming=True)
        self.data = []

        for example in self.dataset:
            text = example["text"]
            tokenized_text = tokenizer.encode(text, truncation=True, max_length=4096)  # Truncate sequences at 4096 tokens
            vocab_size = tokenizer.vocab_size
            tokenized_text = [min(max(token, 0), vocab_size - 1) for token in tokenized_text]

            # Split long sequences into chunks of size block_size (e.g., 256 tokens)
            for i in range(0, len(tokenized_text), block_size):
                chunk = tokenized_text[i:i + block_size]
                if len(chunk) <= 4096:
                    self.data.append(chunk)
                else:
                    logger.warning(f"Skipping chunk of size {len(chunk)} since it exceeds max length 4096")
            if len(self.data) > 100_000:
                break

        logger.info(f"✅ Loaded {len(self.data)} training examples in {time.time() - start:.2f}s.")
        logger.info(f"Token ID range: {min([min(x) for x in self.data])} to {max([max(x) for x in self.data])}")
        logger.info(f"Tokenizer vocab size: {vocab_size}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return torch.tensor(self.data[i], dtype=torch.long)

def save_model(model, tokenizer, output_dir, step, optimizer, scheduler, best_loss, generation_config, is_best=False):
    logger.info(f"📂 Saving model checkpoint at step {step} to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save model in safetensors format
    save_file(model.state_dict(), os.path.join(output_dir, "model.safetensors"))
    
    # Save tokenizer
    tokenizer.save_pretrained(output_dir)
    
    # Save generation config in the required format
    generation_config_dict = {
        "_from_model_config": True,
        "bos_token_id": generation_config.bos_token_id,
        "eos_token_id": generation_config.eos_token_id,
        "pad_token_id": generation_config.pad_token_id,
        "transformers_version": generation_config.transformers_version,
        "use_cache": generation_config.use_cache
    }
    with open(os.path.join(output_dir, "generation_config.json"), "w") as f:
        json.dump(generation_config_dict, f, indent=2)
    
    # Save model configuration
    config = model.config
    config_dict = {
        "_name_or_path": output_dir,
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": config.attention_bias,
        "attention_dropout": config.attention_dropout,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "hidden_size": config.hidden_size,
        "initializer_range": config.initializer_range,
        "max_position_embeddings": config.max_position_embeddings,
        "num_attention_heads": config.num_attention_heads,
        "num_hidden_layers": config.num_hidden_layers,
        "vocab_size": config.vocab_size
    }
    
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    # Save training state
    state = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_loss': best_loss
    }
    torch.save(state, os.path.join(output_dir, 'training_state.pt'))
    
    if is_best:
        best_model_dir = os.path.join(os.path.dirname(output_dir), 'best_model')
        os.makedirs(best_model_dir, exist_ok=True)
        save_file(model.state_dict(), os.path.join(best_model_dir, "model.safetensors"))
        tokenizer.save_pretrained(best_model_dir)
    logger.info("✅ Checkpoint saved.")

def train(args):
    logger.info("🚀 Initializing training...")
    set_seed(args.seed)

    logger.info("🔤 Loading tokenizer...")
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    vocab_size = tokenizer.vocab_size
    logger.info(f"Tokenizer vocabulary size: {vocab_size}")

    # Check pad_token_id validity
    logger.info(f"Pad token ID: {tokenizer.pad_token_id}")
    if tokenizer.pad_token_id >= vocab_size:
        logger.warning("Pad token ID is out of bounds. Setting to default value 0.")
        tokenizer.pad_token_id = 0

    logger.info(f"✅ Tokenizer loaded in {time.time() - start:.2f}s.")

    logger.info("🧠 Initializing model...")
    
    # Get vocabulary size from tokenizer
    vocab_size = len(tokenizer)
    print(f"vocab_size:", vocab_size)
    
    # Create model configuration with reduced memory usage
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=2048,  
        num_hidden_layers=24,  
        num_attention_heads=16,  
        intermediate_size=4096,  
        max_position_embeddings=4096,
        use_cache=False,
        gradient_checkpointing=True,
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        attention_bias=False,
        attention_dropout=0.1,
        bos_token_id=tokenizer.bos_token_id or 1,
        eos_token_id=tokenizer.eos_token_id or 2,
        pad_token_id=tokenizer.pad_token_id or 0,
        hidden_act="silu",
        initializer_range=0.01,
        head_dim=64,
        pretraining_tp=1,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        torch_dtype="float16",
        transformers_version="4.44.1"
    )
    
    model = LlamaForCausalLM(config)
    
    # Enable gradient checkpointing to save memory
    model.gradient_checkpointing_enable()
    
    # Convert to half precision
    model = model.half()
    
    model.train()

    generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False
    )
    model.generation_config = generation_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🖥️ Using device: {device}")

    # Move model to device
    model.to(device)

    # If multiple GPUs are available, use DataParallel
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    logger.info("🔧 Setting up optimizer and scheduler...")
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    num_training_steps = len(train_dataloader) * args.num_epochs
    scheduler = get_scheduler(
        name="cosine_with_restarts",
        optimizer=optimizer,
        num_warmup_steps=int(0.1 * num_training_steps),
        num_training_steps=num_training_steps,
        num_cycles=4
    )

    # Initialize GradScaler for mixed precision training
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "runs"))
    global_step = 0
    best_loss = float("inf")

    for epoch in range(args.num_epochs):
        logger.info(f"📚 Epoch {epoch + 1}/{args.num_epochs} started.")
        total_loss = 0

        model.train()

        for step, batch in enumerate(train_dataloader):
            batch = batch.to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(batch, labels=batch)
                loss = outputs.loss

            # Scaled backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            if (step + 1) % args.logging_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                avg_loss = total_loss / args.logging_steps
                logger.info(f"Epoch {epoch+1} | Step {step+1} | Loss: {avg_loss:.4f}")
                writer.add_scalar("Loss/train", avg_loss, global_step)
                total_loss = 0

            global_step += 1

            # Free up memory after each step
            torch.cuda.empty_cache()

        # Free up memory at the end of each epoch
        torch.cuda.empty_cache()

        # Save model checkpoint
        save_model(model, tokenizer, args.output_dir, global_step, optimizer, scheduler, best_loss, generation_config)

    writer.close()
    logger.info("🎉 Training finished. TensorBoard writer closed.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="deepseek-ai/deepseek-llm-7b-base")
    parser.add_argument("--tokenizer_name", type=str, default="deepseek-ai/deepseek-llm-7b-base")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--block_size", type=int, default=128)  
    parser.add_argument("--batch_size", type=int, default=1)    
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Number of gradient accumulation steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train(args)

if __name__ == "__main__":
    main()
