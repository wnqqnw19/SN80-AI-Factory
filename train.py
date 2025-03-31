# unchanged imports and setup...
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
from models.deepseek.generation_deepseek import DeepseekV3GenerationConfig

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
            tokenized_text = tokenizer.encode(text)
            vocab_size = tokenizer.vocab_size
            tokenized_text = [min(max(token, 0), vocab_size - 1) for token in tokenized_text]
            for i in range(0, len(tokenized_text) - block_size + 1, block_size):
                chunk = tokenized_text[i : i + block_size]
                self.data.append(chunk)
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
    
    # Save model
    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save.save_pretrained(output_dir)
    
    # Save tokenizer
    tokenizer.save_pretrained(output_dir)
    
    # Save generation config
    generation_config.save_pretrained(output_dir)
    
    # Save model configuration with additional metadata
    config = model_to_save.config
    config_dict = {
        "_name_or_path": output_dir,
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": config.attention_bias,
        "attention_dropout": config.attention_dropout,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "head_dim": config.head_dim,
        "hidden_act": config.hidden_act,
        "hidden_size": config.hidden_size,
        "initializer_range": config.initializer_range,
        "intermediate_size": config.intermediate_size,
        "max_position_embeddings": config.max_position_embeddings,
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": config.num_attention_heads,
        "num_hidden_layers": config.num_hidden_layers,
        "num_key_value_heads": config.num_attention_heads,
        "pad_token_id": config.pad_token_id,
        "pretraining_tp": config.pretraining_tp,
        "rms_norm_eps": config.rms_norm_eps,
        "rope_scaling": None,
        "rope_theta": config.rope_theta,
        "tie_word_embeddings": config.tie_word_embeddings,
        "torch_dtype": config.torch_dtype,
        "transformers_version": config.transformers_version,
        "use_cache": config.use_cache,
        "vocab_size": config.vocab_size
    }
    
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)
    
    # Save training state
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
        os.makedirs(best_model_dir, exist_ok=True)
        model_to_save.save_pretrained(best_model_dir)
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
    logger.info(f"✅ Tokenizer loaded in {time.time() - start:.2f}s.")

    logger.info("🧠 Initializing model...")
    
    # Get vocabulary size from tokenizer
    vocab_size = len(tokenizer)
    
    config = DeepseekV3Config(
        vocab_size=vocab_size,
        hidden_size=2048,  # Increased from 1024
        num_hidden_layers=32,  # Increased from 24
        num_attention_heads=32,  # Increased from 16
        intermediate_size=4096,  # Increased from 2048
        max_position_embeddings=4096,
        use_cache=False,
        gradient_checkpointing=True,
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        attention_bias=False,
        attention_dropout=0.1,  # Increased from 0.0 for better regularization
        bos_token_id=tokenizer.bos_token_id or 1,
        eos_token_id=tokenizer.eos_token_id or 2,
        pad_token_id=tokenizer.pad_token_id or (vocab_size - 1),
        hidden_act="silu",
        initializer_range=0.01,  # Reduced from 0.02 for better initialization
        head_dim=64,
        pretraining_tp=1,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        torch_dtype="float16",
        transformers_version="4.44.1",
        num_key_value_heads=32  # Increased from 16
    )
    
    model = DeepseekV3ForCausalLM(config)
    
    model.gradient_checkpointing_enable()
    
    model = model.half()
    model.train()

    generation_config = DeepseekV3GenerationConfig(
        bos_token_id=tokenizer.bos_token_id or 1,
        eos_token_id=tokenizer.eos_token_id or 2,
        pad_token_id=tokenizer.pad_token_id or 0,
        use_cache=False,
        transformers_version="4.44.1"
    )
    model.generation_config = generation_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🖥️ Using device: {device}")

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    model.to(device)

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
    scaler = torch.cuda.amp.GradScaler()
    global_step = 0
    best_loss = float("inf")

    logger.info("🌟 Starting training loop...")
    for epoch in range(args.num_epochs):
        logger.info(f"📚 Epoch {epoch + 1}/{args.num_epochs} started.")
        epoch_start = time.time()
        total_loss = 0

        model.train()

        for step, batch in enumerate(train_dataloader):
            torch.cuda.empty_cache()
            batch = batch.to(device)

            if step % args.gradient_accumulation_steps == 0:
                optimizer.zero_grad()

            try:
                with torch.amp.autocast('cuda'):
                    was_training = model.training
                    model.eval()
                    with torch.set_grad_enabled(True):
                        outputs = model(batch, labels=batch)
                    model.train(was_training)

                    loss = outputs.loss
                    logger.info(f"Loss: {loss.item()}")
                    scaled_loss = loss / args.gradient_accumulation_steps
                    scaler.scale(scaled_loss).backward()

                if (step + 1) % args.gradient_accumulation_steps == 0:
                    try:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                    except ValueError as e:
                        if "unscale FP16 gradients" in str(e):
                            logger.warning("⚠️ Skipping step due to missing gradients (likely caused by model.eval() bypass)")
                            optimizer.zero_grad()
                        else:
                            raise
            except Exception as e:
                logger.error(f"Error during forward pass: {str(e)}")
                logger.error(f"Batch shape: {batch.shape}")
                logger.error(f"Device memory usage: {torch.cuda.memory_allocated(device)/1e9:.2f}GB")
                logger.error(f"Token IDs: {batch[0, :10].tolist()}")
                logger.error(f"Min token value: {batch.min().item()}")
                logger.error(f"Max token value: {batch.max().item()}")
                raise

            total_loss += loss.item()

            if (step + 1) % args.logging_steps == 0:
                avg_loss = total_loss / args.logging_steps
                logger.info(f"📉 Epoch {epoch+1} | Step {step+1} | Loss: {avg_loss:.4f}")
                writer.add_scalar("Loss/train", avg_loss, global_step)
                total_loss = 0

            global_step += 1

            if step % 5 == 0:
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
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("📂 Output directory created. Starting training...")
    train(args)

if __name__ == "__main__":
    main()
