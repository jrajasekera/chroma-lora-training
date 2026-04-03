# Hyperparameter Guide

Chroma converges significantly faster than SDXL. All values below are community-validated.

## Training Steps

| Dataset Size | Recommended Steps | Notes |
|-------------|-------------------|-------|
| 10–20 images | 1,000–2,000 | Monitor samples at 500-step intervals |
| 20–40 images | 2,000–3,000 | Sweet spot for most character LoRAs |
| 40–80 images | 2,500–4,000 | Style LoRAs often need more steps |
| 80+ images | 3,000–5,000 | Overfitting risk increases past 4,000 |

Most users report optimal results around 2,500–3,500 steps.

## Learning Rate

| Scenario | Recommended LR |
|----------|---------------|
| Default (character, style) | `1e-4` |
| Sensitive / photorealistic subjects | `5e-5` |
| Aggressive convergence (style transfer) | `1.5e-4` |
| Manual LR halving mid-run | Start `8e-5`, halve when convergence slows |

**Reduce LR if:** samples look distorted early in training, or loss curve spikes.
**Increase LR if:** trigger word has weak effect after expected step count.

A cosine LR scheduler (`lr_scheduler: "cosine"`) is available but not well-documented for Chroma. Constant LR is the safe default.

## LoRA Rank (Dim) and Alpha

| Rank | Alpha | Use Case |
|------|-------|----------|
| 16 | 16 | **Default** — characters, concepts, most use cases |
| 32 | 32 | Complex styles, more expressive subjects |
| 64 | 64 | Photorealistic skin texture, detailed styles |
| 8 | 8 | Low-VRAM, simple concepts |

Keep alpha equal to rank (ratio 1:1) for stable scaling. Higher rank = larger file + greater overfitting risk.

## Optimizer

`adamw8bit` (bitsandbytes) is the default and best choice for VRAM-constrained training. It runs optimizer states in 8-bit precision, dramatically reducing memory vs full `adamw`.

## Batch Size and Gradient Accumulation

With 24GB VRAM and `quantize: true`, batch size 1 is the stable baseline. Increase effective batch size via gradient accumulation:

```yaml
batch_size: 1
gradient_accumulation: 2    # Effective batch = 2
```

No extra VRAM cost for gradient accumulation.

## Caption Dropout Rate

| Rate | Use Case |
|------|----------|
| 0.05 (5%) | Default — good balance |
| 0.10 (10%) | Style LoRAs, improved generalization |
| 0.15 (15%) | Maximum generalization, slight quality trade-off |
| 0.00 (0%) | Only if every caption is critically important |

## Presets by LoRA Type

### Character / Person

```yaml
network:
  linear: 16
  linear_alpha: 16
train:
  steps: 2000        # For 20-40 images
  lr: 1e-4
datasets:
  caption_dropout_rate: 0.05
  resolution: [512, 768, 1024]
```

Caption strategy: describe pose, expression, background, lighting. Do NOT describe physical traits.

### Art Style

```yaml
network:
  linear: 32
  linear_alpha: 32
train:
  steps: 3000        # 50-100+ images preferred
  lr: 1e-4
datasets:
  caption_dropout_rate: 0.10
  resolution: [512, 768, 1024]
```

Caption strategy: describe image content thoroughly. Do NOT include style-description words that should be triggered.

### Object / Product

```yaml
network:
  linear: 16
  linear_alpha: 16
train:
  steps: 1500        # 15-25 images typical
  lr: 1e-4
datasets:
  caption_dropout_rate: 0.05
  resolution: [512, 768, 1024]
```

Caption strategy: describe context, orientation, background. Do NOT describe the object's defining characteristics.

## Parameter Summary Table

| Parameter | Default | Low-VRAM | High-Quality Style |
|-----------|---------|----------|--------------------|
| `linear` (rank) | 16 | 8 | 32–64 |
| `linear_alpha` | 16 | 8 | 32–64 |
| `lr` | 1e-4 | 1e-4 | 5e-5 |
| `steps` | 2000 | 1500 | 3000–4000 |
| `optimizer` | adamw8bit | adamw8bit | adamw8bit |
| `batch_size` | 1 | 1 | 1–2 |
| `gradient_checkpointing` | true | true | true |
| `quantize` | true | true | false (if VRAM allows) |
| `dtype` | bf16 | bf16 | bf16 |
| `caption_dropout_rate` | 0.05 | 0.05 | 0.10 |
| `noise_scheduler` | flowmatch | flowmatch | flowmatch |
| `train_text_encoder` | false | false | false |
