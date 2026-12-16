# Image Similarity and Metric Learning with a Siamese Network

**EEB532 Pattern Recognition · Final Project · Topic 1**

Student: Lin Yen-Chen (林晏辰) · Student ID: s1154853

This project runs, explains and extends the official PyTorch
[Siamese Network example](https://github.com/pytorch/examples/tree/main/siamese_network).
The network decides whether two images belong to the same class. I reproduced the original
MNIST result, then added experiments that test how well the learned similarity holds up on a
harder dataset, with a different way of combining the two branches, and on classes the model
never saw during training.

* Full report (GitHub Pages): https://kevin-s1154853.github.io/s1154853/
* Demonstration video: https://youtu.be/OuVKyBJD62A
* Presentation slides: [`slides/Siamese_Network_eng_s1154853.pptx`](slides/Siamese_Network_eng_s1154853.pptx)

## Repository contents

| Path | Contents |
|---|---|
| `index.html` | Final project report |
| `README.md` | This file |
| `main.py` | Original PyTorch example, unmodified (BSD-3-Clause, see credits) |
| `experiments.py` | My extended experiment script |
| `requirements.txt` | Python packages |
| `results/architecture.png` | Model architecture diagram |
| `results/summary.csv` | One row of final metrics per experiment |
| `results/<run>/` | Per-run `metrics.csv`, `summary.json` and figures |
| `results/baseline_log.txt` | Console log of the original `main.py` run |
| `papers/` | Reference papers |
| `slides/` | Presentation slides |

## How the model works

![ResNet-18 Siamese network architecture](results/architecture.png)

```
image 1 ──► ResNet-18 (shared weights) ──► f1 (512-d) ─┐
                                                       ├─► combine ─► Linear 256 ─► ReLU ─► Linear 1 ─► sigmoid ─► similarity score
image 2 ──► ResNet-18 (same network)   ──► f2 (512-d) ─┘
```

* **Shared weights.** `forward_once()` is called for both images, so both pass through the
  same ResNet-18. Similar images should therefore receive similar embeddings.
* **Backbone.** torchvision ResNet-18 with random initialisation. The first convolution is
  changed to accept one grayscale channel and the classification layer is removed, which leaves
  a 512-dimensional embedding.
* **Combining the two branches.** The original code concatenates `[f1, f2]` (1024-d).
  `experiments.py` can instead use `|f1 − f2|` (512-d), the element-wise distance used by
  Koch et al. (2015).
* **Training pairs.** Each epoch draws 60,000 random pairs: half from the same class
  (target 1) and half from different classes (target 0).
* **Loss and decision.** Binary cross-entropy (`nn.BCELoss`) between the sigmoid score and the
  target. At test time a pair counts as "same class" when the score is above 0.5.
* **Optimisation.** Adadelta (lr = 1.0), StepLR (gamma = 0.7 every epoch), batch size 64,
  14 epochs, seed 1. These are the defaults of `main.py` and were kept unchanged.

## What I changed or added (`experiments.py`)

1. **Fixed, balanced test pairs.** `main.py` draws new random test pairs every time it is
   evaluated, so its accuracy changes from run to run. I generate 10,000 test pairs once
   (5,000 same-class, 5,000 different-class, seed 12345) and reuse them for every epoch and run.
2. **`--dataset fashion`**: Fashion-MNIST as a harder dataset.
3. **`--holdout 7,8,9`**: classes left out of training and tested separately, to check whether
   the model learned a general similarity or only the training classes.
4. **`--head absdiff`**: the `|f1 − f2|` combination from Koch et al. (2015).
5. **Extra evaluation**: ROC-AUC, score histograms, ROC curves, t-SNE of the embeddings and the
   most confident mistakes, all saved automatically.

The model, loss, optimiser and schedule are the same as in `main.py`.

## Results

Hardware: NVIDIA GeForce RTX 4070 · PyTorch 2.15.0+cu134 · Python 3.14 · Windows.
Each run takes about 4.5–5 minutes.

| Run | Train classes | Test set | Accuracy | ROC-AUC | Errors / 10,000 |
|---|---|---|---|---|---|
| `main.py` (original) | all 10 digits | random pairs | 99.55 % | – | 45 |
| `mnist_concat` | all 10 digits | fixed pairs | 99.56 % | 0.9998 | 44 |
| `fashion_concat` | all 10 items | fixed pairs | 94.83 % | 0.9903 | 517 |
| `fashion_absdiff` | all 10 items | fixed pairs | 94.57 % | 0.9890 | 543 |
| `mnist_concat_holdout789` | digits 0–6 | seen (0–6) | 99.76 % | 1.0000 | 24 |
| | | **unseen (7, 8, 9)** | **73.02 %** | **0.7815** | **2,698** |
| `mnist_absdiff_holdout789` | digits 0–6 | seen (0–6) | 99.72 % | 0.9997 | 28 |
| | | **unseen (7, 8, 9)** | **60.36 %** | **0.6433** | **3,964** |

Chance level for every test set is 50 %, because the pairs are balanced.

### Findings

1. **Reproduction.** With fixed test pairs the model reaches 99.56 %, matching the 99.55 % of
   the original script. `main.py` prints the accuracy rounded to a whole number, so its last
   line shows "100 %".
2. **Harder data.** On Fashion-MNIST the error count rises from 44 to 517. The final test loss
   (0.141) is also about twice the training loss (0.075), so the model fits the training pairs
   better than new pairs.
3. **Unseen classes.** When digits 7, 8 and 9 are removed from training, accuracy on pairs of
   those digits falls to 73.02 %, against 99.76 % on the training digits. The similarity the
   network learned is largely specific to the classes it was trained on.
4. **Combining the branches.** On Fashion-MNIST, concatenation and `|f1 − f2|` give almost the
   same result (94.83 % vs 94.57 %). On unseen digits, `|f1 − f2|` was clearly worse
   (60.36 % vs 73.02 %). I expected the opposite. Possible reasons are discussed in the report.

**Limitations:** every setting was run once (seed 1), only 7 classes were used for training in
the hold-out runs, and the `|f1 − f2|` head is not a full reproduction of Koch et al. (they used
a single weighted layer, regularisation and data augmentation).

## How to run

Tested on Windows 11 with PowerShell and an NVIDIA GPU. The code also runs on a CPU, more slowly.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CUDA build; choose the command for your system at pytorch.org/get-started/locally)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
pip install -r requirements.txt

# 3. Check the GPU
python -c "import torch; print(torch.cuda.is_available())"

# 4. Original example
python main.py --epochs 14 --save-model

# 5. My experiments (MNIST / Fashion-MNIST are downloaded automatically to ../data)
python -u experiments.py --dataset mnist   --head concat
python -u experiments.py --dataset fashion --head concat
python -u experiments.py --dataset fashion --head absdiff
python -u experiments.py --dataset mnist   --head concat  --holdout 7,8,9
python -u experiments.py --dataset mnist   --head absdiff --holdout 7,8,9
```

Each run writes to `results/<run name>/` and adds one row to `results/summary.csv`.
Model weights (`model.pt`, about 45 MB each) are not included in the repository.

Options: `--epochs`, `--batch-size`, `--lr`, `--gamma`, `--seed`, `--train-pairs`,
`--test-pairs`, `--data` (dataset folder), `--out` (results folder), `--name` (run name).

## References

1. G. Koch, R. Zemel, R. Salakhutdinov. *Siamese Neural Networks for One-shot Image Recognition.* ICML Deep Learning Workshop, 2015.
2. F. Schroff, D. Kalenichenko, J. Philbin. *FaceNet: A Unified Embedding for Face Recognition and Clustering.* CVPR 2015. [arXiv:1503.03832](https://arxiv.org/abs/1503.03832)
3. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
4. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-Based Learning Applied to Document Recognition.* Proc. IEEE, 1998 (MNIST).
5. H. Xiao, K. Rasul, R. Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)

## Credits

* `main.py` and the model design come from
  [pytorch/examples – siamese_network](https://github.com/pytorch/examples/tree/main/siamese_network),
  released under the BSD-3-Clause license.
* `experiments.py` reuses that model definition; the experiment design, evaluation, figures and
  analysis are my own work. AI tools were used to help write code and documentation.
