# Troubleshooting

## Quick Diagnosis

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Samples identical to training images | Overfitting | Use earlier checkpoint, lower LR, add more images |
| Trigger word has no effect | Underfitting | More steps, verify trigger in captions, raise LR |
| Blurry/distorted outside training context | Overfitting | Earlier checkpoint, lower rank, more caption dropout |
| Loss spikes | Wrong scheduler or dtype | Verify `noise_scheduler: "flowmatch"` and `dtype: bf16` |
| CUDA OOM | Insufficient VRAM | Enable quantize, gradient checkpointing, drop 1024 res |
| Training crashes immediately | Text encoder training enabled | Set `train_text_encoder: false` |
| Poor style transfer | Too few images / low rank | More images (80+), increase rank to 32 |
| Inconsistent quality across prompts | Caption issues | Review caption consistency, increase dropout rate |

## Overfitting

**Signs:**
- Generated samples look identical to training images
- Using the LoRA outside training context produces distorted/blurry results
- Loss converges too fast and training images are "baked in"

**Fixes (in order of priority):**

1. Use an earlier checkpoint (the primary fix — test step 1000, 1500, 2000)
2. Lower learning rate: `5e-5` instead of `1e-4`
3. Add more diverse training images
4. Increase `caption_dropout_rate` to 0.10–0.15
5. Lower LoRA rank from 32 to 16

## Underfitting

**Signs:**
- Trigger word has weak or no effect on generated images
- Samples look nothing like the training concept
- No visible learning in sample outputs across checkpoints

**Fixes:**

1. Increase total training steps
2. Raise learning rate slightly: `1.5e-4`
3. Verify trigger word appears in **every** caption file
4. Check dataset for inconsistent or missing `.txt` caption files
5. Reduce `caption_dropout_rate` to 0.00 temporarily to verify captions work

## Out of Memory (OOM)

**Standard OOM config:**

```yaml
model:
  quantize: true               # 8-bit mixed precision (must be true)
train:
  gradient_checkpointing: true
  batch_size: 1
  gradient_accumulation: 1
datasets:
  resolution: [512, 768]       # Drop 1024 from resolution list
```

**If still OOM:**
- Try the FP8 Chroma variant with `dtype: fp8` (support varies by ai-toolkit version)
- Reduce `max_step_saves_to_keep` to free disk I/O pressure
- Close any other GPU processes: `nvidia-smi` to check, `kill -9 <PID>` to terminate

**VRAM budget at training (approximate):**

| Config | Estimated VRAM |
|--------|---------------|
| quantize + checkpointing + res [512, 768, 1024] | ~22–24 GB |
| quantize + checkpointing + res [512, 768] | ~18–20 GB |
| No quantize + res [512, 768, 1024] | ~28+ GB (OOM on 24GB) |

## Loss Instability

Chroma uses a custom timestep distribution specifically designed to prevent loss spikes. If you still see instability:

1. **Verify settings:** `noise_scheduler: "flowmatch"` and `dtype: bf16` — other values are not guaranteed to work
2. **Check dataset:** corrupt images or empty caption files can cause erratic loss
3. **Lower learning rate:** spikes often indicate LR is too aggressive
4. **Check for mixed content:** if training images have wildly different styles/subjects, this can cause oscillation

## Common Environment Errors

### `ModuleNotFoundError: No module named 'torch'`

venv not activated. Run `source ~/ai-toolkit/venv/bin/activate`.

### `RuntimeError: CUDA out of memory`

See OOM section above.

### `FileNotFoundError` for model path

Either the HuggingFace download failed or the local path is wrong. Check:
- Internet connectivity for HF downloads
- Exact path spelling for local checkpoints
- HF cache at `~/.cache/huggingface/`

### Training produces all-black or all-white samples

Likely a dtype mismatch or model loading issue. Verify `arch: "chroma"` and `dtype: bf16`.

### `KeyError` or unexpected warnings about LoRA layers

You may be loading a FLUX LoRA into Chroma. Purpose-trained Chroma LoRAs are required for clean results.
