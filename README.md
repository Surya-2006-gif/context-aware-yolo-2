# Context-Aware YOLO: Object Verification with a Learned Context Selector and Hopfield Memory

An experiment in checking whether a detected object is *plausible given its surrounding context*. A YOLO11s-OBB detector finds tools in an image, a small transformer picks which part of the image is the most informative context for each object, and a Hopfield-style associative memory of context embeddings is used to judge whether the predicted class agrees with that context.

> **Status: research prototype.** The detector is trained and evaluated on a small validation set. The context selector was trained, but there is no held-out evaluation of it or of the final verification step. See [Limitations](#limitations) before relying on any number here.

---

## Method

### 1. Detection
- `YOLO11s-OBB` (Ultralytics 8.3.204), fine-tuned from `yolo11s-obb.pt` to detect 5 classes of oriented boxes: `screwdriver, comb, knife, pen, toothbrush`.
- 30 epochs, `imgsz=240`, trained on an RTX 4050 Laptop GPU (6 GB). Notebook: `training.ipynb`.

### 2. Synthetic multi-object scenes
The original images contain mostly one object, so contexts are created by composing images.
- `random_image_merger.py`: with probability 0.5 merges two images horizontally or vertically (labels rescaled); otherwise keeps the image as is.
- `random_image_merger2.py`: shuffles the images and builds, per sample:
  - 25% single image,
  - 25% "tilted" pair (each image rotated by a random angle in ±30°, placed side by side, OBB labels transformed),
  - 50% four-image collage: 70% 2×2 (640×640 cells), 15% 1×4 (400×800 cells), 15% 4×1 (800×400 cells), padded with `resize_and_pad`.

### 3. Four context proposals per object
For every object (axis-aligned extent of its OBB) the following crops are proposed:

| Key | Context | Crop |
|---|---|---|
| 1 | Column | full-height strip covering the object's x-range |
| 2 | Row | full-width strip covering the object's y-range |
| 3 | Box2x | box extended to 2× its size around the object centre |
| 4 | Full | the whole image |

### 4. Human annotation of the "best context"
`context_annotator.py` is an interactive matplotlib tool. For each object it shows the four crops; press `1`–`4` to choose the best, `space` to skip, `q` to quit (it resumes where it stopped). It stores the L2-normalised **CLIP ViT-B/32** embedding of the chosen crop as `{image}_obj{i}.npz` (`cls`, `embedding`). These are the training targets for the selector.

### 5. Context memory (`context_embeddings.ipynb`)
- Context images are grouped by object into 13 clusters (comb ×2, knife ×3, pen ×3, screwdriver ×3, toothbrush ×2; about 26–39 images each) under `data_uniform/{object}/context/{sub_context}/`.
- Each image is embedded with CLIP ViT-B/32; the per-cluster **median embedding** gives a `13 × 512` memory matrix, saved as `median_matrix.pkl`.
- The embeddings are visualised with a 3D UMAP (cosine metric).

### 6. Learned context selector (`context_model.ipynb`)
Input: the 4 context embeddings of an object plus its object embedding (OBB-warped crop). Architecture:
- 4 × multi-head attention blocks (8 heads, 512-d, residual + LayerNorm),
- MLP (512 → 1024 → 512, GELU, dropout 0.1, residual + LayerNorm),
- an attention-based aggregator that outputs one 512-d vector.

Trained to predict the annotated best-context embedding with `loss = 1 − cosine(pred, target)`, AdamW, lr 1e-4, 50 epochs, one object at a time, 719 images per epoch. Weights saved as `hopfield_context_model.pth`.

### 7. Verification with Hopfield retrieval
For a detected object with predicted class *c*:
1. Take the best-context embedding **q_ctx** (see Inference).
2. Take the CLIP **text** embedding **q_txt** of the class name.
3. Retrieve from the memory `X` with a modern-Hopfield update: `ξ = softmax(β · X q) X`, with β = 8, for both queries.
4. Compute the cosine similarity of the two retrieved vectors. If it is **> 0.9** the box is drawn green ("CORRECT"), otherwise red ("BAD CONTEXT").

Idea: if a detected "pen" sits in a context that the memory associates with pens, both retrievals land near the same stored context clusters and the similarity is high.

---

## Tests done

| Test | Data | Status |
|---|---|---|
| YOLO11s-OBB validation | 20 images, 22 instances | Done |
| Selector training loss | training set only (719 images / epoch) | Done |
| Single-image check of the verification step | 1 image in `context_embeddings.ipynb` | Done (anecdotal) |
| End-to-end evaluation on held-out scenes | n/a | **Not done** |
| Held-out evaluation of the context selector | n/a | **Not done** |
| Ablation: selector vs. fixed context (e.g. always Full) | n/a | **Not done** |
| Choosing β and the 0.9 threshold on data | n/a | **Not done** |

## Results

**Detector** (`runs/obb/train4/weights/best.pt`, 9,700,722 parameters, 22.3 GFLOPs, ~4.2 ms inference per image):

| Class | Images | Instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| all | 20 | 22 | 0.965 | 0.626 | 0.823 | 0.604 |
| screwdriver | 4 | 6 | 0.969 | 0.667 | 0.724 | 0.574 |
| comb | 5 | 5 | 0.957 | 0.800 | 0.906 | 0.588 |
| knife | 7 | 7 | 0.901 | 0.857 | 0.953 | 0.633 |
| pen | 2 | 2 | 1.000 | 0.807 | 0.995 | 0.847 |
| toothbrush | 2 | 2 | 1.000 | 0.000 | 0.537 | 0.376 |

**Context selector** (training loss, mean cosine loss):

| Epoch | Dataset loss (summed over objects of an image, averaged) | Per-object loss |
|---|---|---|
| 1 | 1.7232 | 0.4227 |
| 50 | 0.0911 | 0.0445 |




## Repository contents

| File | Purpose |
|---|---|
| `random_image_merger.py` | Simple horizontal/vertical merge augmentation |
| `random_image_merger2.py` | Tilt + 2×2 / 1×4 / 4×1 collage generator |
| `context_annotator.py` | Interactive annotation of best context and CLIP embedding export |
| `training.ipynb` | YOLO11s-OBB training and validation |
| `context_embeddings.ipynb` | Context clusters, median memory, UMAP, single-image verification test |
| `context_model.ipynb` | Builds training pickles and trains the context selector |
| `final2_end_to_end trained.py` | Full pipeline: YOLO → context selection → Hopfield verification → annotated image |

**Not included in the repo:** the dataset, `best.pt`, `hopfield_context_model.pth`, `median_matrix.pkl`, and the generated data folders.

## How to rerun

This is a local (Windows, GPU) workflow rather than Colab notebooks; adapt the paths at the top of each file first.

1. **Install:** `pip install ultralytics torch torchvision opencv-python numpy pillow scikit-learn matplotlib umap-learn tqdm` and `pip install git+https://github.com/openai/CLIP.git`.
2. **Dataset:** prepare a YOLO-OBB dataset (`dataset/images/{train,val}`, `dataset/labels/{train,val}`, `data.yaml`) with classes `screwdriver, comb, knife, pen, toothbrush`.
3. **Train the detector:** run `training.ipynb`. Note the path of `best.pt`.
4. **Build collages:** run `random_image_merger.py` (→ `best_context_images`, `best_context_labels`) and `random_image_merger2.py` (→ `best_context_images_2`, `best_context_labels_2`).
5. **Annotate:** run `context_annotator.py` and press 1–4 per object. This writes the `.npz` targets.
6. **Build the memory:** put the context images under `data_uniform/{object}/context/{sub_context}/` and run `context_embeddings.ipynb`. It saves `median_matrix.pkl`.
7. **Train the selector:** run `context_model.ipynb`. It saves `hopfield_context_model.pth`.
8. **Run the pipeline:** set `YOLO_WEIGHTS`, `MEDIAN_EMBEDDINGS_PATH` and the test image path in `final2_end_to_end trained.py`, **add the missing `load_state_dict` line** (Limitation 1), then `python "final2_end_to_end trained.py"`.

