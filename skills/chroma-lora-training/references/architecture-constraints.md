# Architecture Constraints

Chroma is an 8.9B parameter text-to-image model built on a modified FLUX.1-schnell architecture. Three architectural differences directly affect LoRA training behavior.

## Key Differences from FLUX

| Feature | FLUX.1 | Chroma | Training Impact |
|---------|--------|--------|-----------------|
| Parameter count | 12B | 8.9B | Slightly faster convergence |
| Modulation layer | 3.3B parameters | 250M replacement | Reduced model complexity |
| CLIP text encoder | Pooled CLIP conditioning | Removed | `train_text_encoder: false` is mandatory |
| Scheduler | Lognormal timestep distribution | FlowMatch with custom timestep distribution | Must use `noise_scheduler: "flowmatch"` |
| Base model | FLUX.1-dev / FLUX.1-schnell | FLUX.1-schnell derivative | FLUX LoRAs partially compatible but imperfect |
| Attention | Standard | MMDIT masking to prevent attention drift | Stable attention during training |
| License | Varies (dev is restricted) | Apache 2.0, no content restrictions | No usage limitations |

## Constraint 1: No Text Encoder Training

Chroma removed the pooled CLIP conditioning that FLUX used to drive its modulation layer. The `train_text_encoder` flag **must** be `false`.

**What happens if set to `true`:** Training will either fail outright or produce garbage outputs. There is no valid CLIP encoder to train.

```yaml
# MANDATORY — do not change
train:
  train_text_encoder: false
```

## Constraint 2: Flow-Matching Scheduler

Chroma uses a FlowMatch/rectified-flow scheduler with a custom timestep distribution (not lognormal like FLUX). This distribution was specifically designed to prevent loss spikes at the distribution tails.

```yaml
# MANDATORY — do not change
train:
  noise_scheduler: "flowmatch"
```

**If you see loss spikes:** Verify this setting first. Using the wrong scheduler is the most common cause of unstable training.

## Constraint 3: bf16 Precision

Chroma was trained and distributed in bfloat16. Other dtypes (fp16, fp32) are not guaranteed to produce correct results during training.

```yaml
# MANDATORY — do not change
train:
  dtype: bf16
```

## FLUX LoRA Compatibility

Existing FLUX.1 LoRAs produce usable but imperfect results when loaded into Chroma — errors will be logged. Purpose-trained Chroma LoRAs are strongly preferred for production use. Do not rely on FLUX LoRA transfer as a substitute for Chroma-specific training.

## VRAM Profile

| Component | Memory (FP16) |
|-----------|--------------|
| Model weights | ~17.8 GB |
| Text encoder (T5) | ~9.6 GB |
| VAE | ~0.2 GB |
| Activations (1024x1024) | ~0.6 GB |
| **Total inference** | **~22 GB** |

With `quantize: true`, 8-bit mixed precision brings the training footprint into 24GB territory. Without quantization, 24GB cards will OOM during training.
