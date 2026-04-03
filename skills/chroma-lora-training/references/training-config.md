# Training Configuration

## ai-toolkit Installation

```bash
# 1. System dependencies (Ubuntu 22.04+)
sudo apt update && sudo apt upgrade -y
sudo apt install -y git git-lfs python3 python3-pip python3-venv build-essential

# 2. Clone with submodules
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
git submodule update --init --recursive

# 3. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 4. Install PyTorch (CUDA 12.6)
pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu126

# 5. Install toolkit
pip install -r requirements.txt
```

Requires Python 3.10+ and a CUDA-capable GPU. Activate venv before every session: `source venv/bin/activate`.

## Creating a Config

```bash
cd ~/ai-toolkit
source venv/bin/activate
cp config/examples/train_lora_chroma_24gb.yaml config/my_chroma_lora.yaml
```

## Full Annotated Config

```yaml
---
job: extension
config:
  name: "my_chroma_lora_v1"          # Output folder/file name
  process:
    - type: 'sd_trainer'
      training_folder: "output"       # Root save directory
      device: cuda:0

      # --- Trigger word ---
      trigger_word: "p3rs0n"          # Unique rare token

      # --- LoRA Network ---
      network:
        type: "lora"
        linear: 16          # Rank (dim). 16 = default.
        linear_alpha: 16    # Alpha. Keep equal to rank for 1:1 scaling.

      # --- Checkpointing ---
      save:
        dtype: float16
        save_every: 250          # Checkpoint interval in steps
        max_step_saves_to_keep: 6
        push_to_hub: false

      # --- Dataset ---
      datasets:
        - folder_path: "/path/to/dataset/training_images"
          caption_ext: "txt"
          caption_dropout_rate: 0.05   # 5% random caption drop
          shuffle_tokens: false
          cache_latents_to_disk: true
          resolution: [ 512, 768, 1024 ]  # Multi-res bucketing

      # --- Training ---
      train:
        batch_size: 1
        steps: 2000
        gradient_accumulation: 1
        train_unet: true
        train_text_encoder: false      # MANDATORY false for Chroma
        gradient_checkpointing: true   # Required for 24GB
        noise_scheduler: "flowmatch"   # MANDATORY for Chroma
        optimizer: "adamw8bit"
        lr: 1e-4

        ema_config:
          use_ema: true
          ema_decay: 0.99

        dtype: bf16                    # MANDATORY for Chroma

      # --- Model ---
      model:
        name_or_path: "lodestones/Chroma"  # HuggingFace auto-download
        # Or local: "/path/to/chroma-unlocked-v50.safetensors"
        arch: "chroma"
        quantize: true                 # 8-bit mixed precision

      # --- Samples ---
      sample:
        sampler: "flowmatch"
        sample_every: 250
        width: 1024
        height: 1024
        prompts:
          - "[trigger] sitting in a coffee shop, natural light, candid photo"
          - "[trigger] professional portrait, studio lighting, white background"
          - "a futuristic city at night, neon lights reflecting on wet pavement"
        neg: ""
        seed: 42
        walk_seed: true
        guidance_scale: 4
        sample_steps: 25

meta:
  name: "[name]"
  version: '1.0'
```

## Config Field Reference

| Field | Required | Notes |
|-------|----------|-------|
| `config.name` | Yes | Determines output folder and file names |
| `trigger_word` | Yes | Must match what's in your caption files |
| `network.linear` | Yes | LoRA rank — see hyperparameter-guide.md |
| `network.linear_alpha` | Yes | Keep equal to rank |
| `datasets.folder_path` | Yes | Absolute path to dataset directory |
| `datasets.caption_ext` | Yes | Usually `"txt"` |
| `datasets.resolution` | Yes | List of resolutions for bucketing |
| `train.steps` | Yes | Total training steps |
| `train.lr` | Yes | Learning rate |
| `train.train_text_encoder` | **Mandatory** | Must be `false` |
| `train.noise_scheduler` | **Mandatory** | Must be `"flowmatch"` |
| `train.dtype` | **Mandatory** | Must be `bf16` |
| `model.name_or_path` | Yes | HF repo ID or local path |
| `model.arch` | Yes | Must be `"chroma"` |
| `model.quantize` | Recommended | `true` for 24GB cards |
| `save.save_every` | Recommended | Checkpoint interval in steps |
| `sample.sample_every` | Recommended | Sample generation interval |
| `sample.prompts` | Recommended | Use `[trigger]` placeholder for trigger word |

## Launching Training

```bash
cd ~/ai-toolkit
source venv/bin/activate

# In a tmux session for persistence
tmux new -s training
python run.py config/my_chroma_lora.yaml

# Detach: Ctrl+B then D
# Re-attach: tmux attach -t training
```

## Monitoring

```bash
# GPU utilization
watch -n 2 nvidia-smi

# Training log
tail -f output/my_chroma_lora_v1/train.log
```

Sample images save to `output/<name>/samples/` at the configured interval.
