# Inference and Evaluation

## Testing Checkpoints

After training, checkpoints are saved in `output/<name>/`. Test multiple checkpoints to find the optimal one:

```python
from diffusers import ChromaPipeline
import torch

pipe = ChromaPipeline.from_pretrained(
    "lodestones/Chroma",
    torch_dtype=torch.bfloat16,
).to("cuda")

# Test each checkpoint
for step in [1000, 1500, 2000, 2500, 3000]:
    lora_path = f"output/my_chroma_lora_v1/my_chroma_lora_v1-{step:06d}.safetensors"
    pipe.load_lora_weights(lora_path)

    image = pipe(
        prompt="p3rs0n, portrait, outdoor lighting",
        num_inference_steps=25,
        guidance_scale=4.0,
    ).images[0]

    image.save(f"test_step_{step}.png")
    pipe.unload_lora_weights()
    print(f"Saved test_step_{step}.png")
```

## Evaluation Strategy

Test each checkpoint with three categories of prompts:

| Category | Purpose | Example |
|----------|---------|---------|
| In-domain | Verify subject fidelity | `"p3rs0n, sitting at a desk, office lighting"` |
| Out-of-domain | Check compositional flexibility | `"p3rs0n, walking in a Tokyo street, neon lights"` |
| No-trigger | Confirm base model isn't degraded | `"a futuristic city at night, neon reflections"` |

**Selection criteria:** Pick the checkpoint that balances:
- Strong subject fidelity on in-domain prompts
- Good compositional flexibility on out-of-domain prompts
- Minimal degradation on no-trigger prompts

Typical sweet spot: steps 2,500–3,500 for 20–40 image datasets.

## Inference Code

```python
from diffusers import ChromaPipeline
import torch

pipe = ChromaPipeline.from_pretrained(
    "lodestones/Chroma",
    torch_dtype=torch.bfloat16,
).to("cuda")

pipe.load_lora_weights(
    "/path/to/output/my_chroma_lora_v1/my_chroma_lora_v1-002500.safetensors"
)

image = pipe(
    prompt="p3rs0n, walking in a Tokyo street, neon lights, cinematic photo",
    num_inference_steps=25,
    guidance_scale=4.0,
    cross_attention_kwargs={"scale": 1.0},  # LoRA strength
).images[0]

image.save("result.png")
```

## LoRA Strength Tuning

The `scale` parameter in `cross_attention_kwargs` controls LoRA influence:

| Scale | Effect | When to Use |
|-------|--------|-------------|
| 1.0 | Full LoRA strength | Default — subject dominates |
| 0.8–0.9 | Slightly reduced | Better composition, slight subject softening |
| 0.7–0.8 | Moderate | Subject too dominant, breaking compositions |
| 0.5–0.7 | Light | Subtle style influence, loose subject reference |
| < 0.5 | Minimal | Barely perceptible effect |

**If the subject overpowers compositions:** reduce scale to 0.7–0.8.
**If the effect is too subtle:** increase scale to 1.0 or use a later checkpoint.

## Inference Parameters

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| `num_inference_steps` | 25 | Good balance of quality and speed |
| `guidance_scale` | 4.0 | Default for Chroma |
| `width` / `height` | 1024 x 1024 | Or other aspect ratios within training resolution range |
| `torch_dtype` | `torch.bfloat16` | Match training dtype |
