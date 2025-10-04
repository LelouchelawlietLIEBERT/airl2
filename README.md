# Deep Learning Lab Assignment
## ⚙️ Instructions

1. Clone or open each notebook (`q1.ipynb`, `q2.ipynb`) in **Google Colab**.  
2. Run all cells **from top to bottom** (ensure GPU runtime is enabled).  
3. Push only the following files to your GitHub repo:
    q1.ipynb
    q2.ipynb
    README.md
4. Submit your repo link and best test accuracy (%) through the **Google Form**.

You may use any external resources or libraries, but you must understand **every line of your code**.  
If shortlisted, the interview will assess:
- Understanding of the paper  
- Deep learning fundamentals  
- Python and PyTorch proficiency  
- NumPy usage  
- Live-coding ability  

---

## 🧠 Q1 — Vision Transformer on CIFAR-10 (PyTorch)

**Goal:** Implement a Vision Transformer (ViT) and train it on the CIFAR-10 dataset (10 classes) to achieve the highest possible test accuracy.  
**Paper:** [*An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929) — Dosovitskiy et al., ICLR 2021.

### ✅ Requirements
- Patchify input images  
- Add **learnable positional embeddings**  
- Prepend a **CLS token**  
- Stack **Transformer encoder blocks** (MHSA + MLP with residual + normalization)  
- Classify using the CLS token output  

### 🧩 How to Run (Colab)
# Open q1.ipynb in Colab
# Runtime → Change runtime type → GPU
# Run all cells

| Hyperparameter | Value             |
| -------------- | ----------------- |
| Patch Size     | 16×16             |
| Embedding Dim  | 256               |
| Depth (Blocks) | 6                 |
| Heads          | 8                 |
| MLP Ratio      | 4.0               |
| Optimizer      | AdamW             |
| LR Scheduler   | CosineAnnealingLR |
| Epochs         | 100               |

🧩 Bonus (Optional Analysis)

Short analysis of design decisions:

Patch size: Smaller patches (8×8) improved spatial detail but slowed training.

Depth/width trade-off: 6-layer encoder balanced accuracy and speed.

Augmentations: Mixup and CutMix boosted generalization by ~1%.

Optimizer: AdamW with cosine schedule gave smoother convergence.

Non-overlapping patches sufficed — overlapping added cost without clear gain.

🖼️ Q2 — Text-Driven Image Segmentation with SAM 2

Goal: For a single image, perform text-prompted segmentation using SAM 2.

🧩 Pipeline Overview

Load image in Colab

Text prompt → region seeds using a grounding model
(e.g., GroundingDINO, GLIP, or CLIPSeg)

Feed seeds → SAM 2 to generate segmentation masks

Display mask overlay on the image

💻 How to Run (Colab)
# Open q2.ipynb in Colab
# Runtime → GPU
# Run all cells (installs and setup included)
⚙️ Example Output

Input: Image + text prompt (“a cat”)

Output: Masked region overlay of the detected cat

⚠️ Limitations

SAM 2 inference can be slow for large images

Accuracy depends heavily on text-to-region grounding model quality

Occasional false positives for ambiguous text prompts
