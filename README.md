# Chroma LoRA Training

End-to-end LoRA fine-tuning skill for the Chroma image generation model (8.9B parameters) using ostris/ai-toolkit.

## What This Skill Covers

- Dataset collection, curation, and resizing for Chroma training
- Automated captioning with Florence-2 and JoyCaption
- YAML config creation from the official Chroma template
- Hyperparameter selection for character, style, and object LoRAs
- Training execution and monitoring on headless Ubuntu
- Checkpoint evaluation and optimal selection
- Inference with trained LoRAs and strength tuning
- Troubleshooting overfitting, underfitting, OOM, and loss instability

## Installation

### Hermes Agent

```bash
hermes skills install jrajasekera/chroma-lora-training/skills/chroma-lora-training
```

### Manual

Copy the `skills/chroma-lora-training/` directory into your agent's skills directory:

```
your-project/
  .claude/skills/chroma-lora-training/
    SKILL.md
    skill.yaml
    references/
      architecture-constraints.md
      dataset-preparation.md
      hyperparameter-guide.md
      inference-and-evaluation.md
      training-config.md
      troubleshooting.md
```

> **Note:** This skill follows the agentskills.io open standard and is
> compatible with Claude Code and other agents that support the format.

## Structure

```
skills/chroma-lora-training/
  SKILL.md                                  # Main skill instructions and workflow
  skill.yaml                                # Dependencies
  references/
    architecture-constraints.md             # Chroma-specific architectural details
    dataset-preparation.md                  # Image collection, quality, captioning
    training-config.md                      # Full annotated config and installation
    hyperparameter-guide.md                 # Parameter selection by use case
    troubleshooting.md                      # Diagnosis tables for common issues
    inference-and-evaluation.md             # Testing checkpoints and LoRA strength
```

## Requirements

- CUDA 12.x with 16-24GB VRAM GPU (24GB recommended)
- Python 3.10+
- Ubuntu 22.04+ or equivalent Linux

## License

MIT
