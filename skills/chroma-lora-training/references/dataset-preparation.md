# Dataset Preparation

Dataset quality is the single biggest determinant of LoRA quality. Poor or inconsistent input images will reliably produce poor LoRAs regardless of hyperparameter tuning.

## Image Count Guidelines

| LoRA Type | Minimum Images | Sweet Spot |
|-----------|---------------|------------|
| Character / Person | 15–20 | 30–60 |
| Art Style | 30–50 | 80–150+ |
| Object / Product | 10–20 | 20–40 |
| Concept / Scene | 15–30 | 40–80 |

Character LoRAs can work with as few as 10 images, but 20–60 high-quality, varied images is more reliable.

## Image Quality Checklist

- High resolution (minimum 512px shortest edge; 1024px preferred)
- Multiple angles, lighting conditions, and backgrounds
- No watermarks, logos, or heavy compression artifacts
- Consistent subject but varied context
- For characters: close-ups ~40-50%, medium shots ~30-40%, full body ~10-20%

## Resizing Images

Standardize to 1024px on the longest edge before training:

```bash
sudo apt install -y imagemagick

mkdir -p dataset/resized
for img in dataset/raw/*.{jpg,jpeg,png}; do
    filename=$(basename "$img")
    convert "$img" -resize "1024x1024>" "dataset/resized/$filename"
done
```

The `>` flag ensures images smaller than 1024px are not upscaled.

## Captioning Strategy

Chroma uses natural language captions (not Booru-style tags). The core principle:

| What to Caption | What NOT to Caption |
|----------------|---------------------|
| Background, setting | Subject's defining physical traits |
| Lighting conditions | Features that should be learned via trigger word |
| Pose, expression | The trigger word's "meaning" in natural language |
| Clothing, accessories | |
| Camera angle | |

**Place the trigger word first** in every caption. Keep caption structure consistent across images.

### Example Captions (trigger word: `p3rs0n`)

```
p3rs0n, standing in a city park, golden hour lighting, casual outfit, smiling
p3rs0n, sitting at a wooden desk, office environment, neutral expression, reading a book
p3rs0n, outdoors in snow, winter coat, laughing
```

### Trigger Word Selection

Choose a unique, rare token unlikely to appear in natural text:
- Good: `p3rs0n`, `sks`, `ohwx`, `zxy123`
- Bad: `person`, `woman`, `style` (too common — will conflict with existing model knowledge)

## Automated Captioning Tools

### Florence-2 (Recommended — fast, ~6GB VRAM)

```bash
git clone https://github.com/MNeMoNiCuZ/florence2-caption-batch.git
cd florence2-caption-batch
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Place images in /input, then run:
python batch.py
# Captions appear as .txt files alongside source images in /output
```

### JoyCaption (Higher quality, ~12GB VRAM)

```bash
git clone https://github.com/MNeMoNiCuZ/joy-caption-batch.git
cd joy-caption-batch
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python caption.py --input /path/to/images --output /path/to/images
```

### Post-Captioning Steps

1. Prepend trigger word to every `.txt` file
2. Review captions for accuracy — auto-captioners sometimes hallucinate
3. Remove any style/subject descriptions that should be learned implicitly
4. Ensure every image has a matching `.txt` file

## Final Dataset Structure

ai-toolkit expects image files and matching `.txt` caption files in the same folder:

```
dataset/
└── training_images/
    ├── image001.jpg
    ├── image001.txt     ← "p3rs0n, sitting at a cafe..."
    ├── image002.png
    ├── image002.txt     ← "p3rs0n, standing outdoors..."
    └── ...
```

No subdirectories. One flat folder with paired files.
