# PR 5 — Sentiment Analysis with RNN, LSTM and GRU

Deep Learning practical (Red & White Skill Education). Binary sentiment classification
(positive/negative) on the IMDB Dataset of 50K Movie Reviews, comparing a SimpleRNN, LSTM
(single + stacked) and GRU, built up from first principles (manual NumPy forward passes,
BPTT, gradient-norm diagnostics) per Module 9.

## Dataset

- **IMDB Dataset of 50K Movie Reviews** — Kaggle:
  https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- Original source: Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
  *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the
  Association for Computational Linguistics (ACL 2011), Stanford AI Lab.
- 50,000 reviews, balanced 25k positive / 25k negative. Download `IMDB Dataset.csv` from the
  Kaggle link above and place it in this folder before running the notebook — **do not** use
  `keras.datasets.imdb`, which is pre-tokenised; this practical requires cleaning/tokenising the
  raw text yourself.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook DL_PR5.ipynb
```

Place `IMDB Dataset.csv` in the same folder as the notebook before running. All random seeds are
fixed (`42`) for reproducibility.

## Preprocessing summary

Lowercase → strip HTML tags (`<br />` etc.) → keep only letters/apostrophes/spaces → collapse
whitespace → drop exact duplicate rows (before the split, to avoid data leakage) → 80/20
stratified train/test split → `Tokenizer(num_words=10000, oov_token='<OOV>')` fit on the
**training** texts only → `pad_sequences(maxlen=200, padding='pre', truncating='pre')`.
Stop-words and apostrophes are deliberately **kept**, since negation words (`not`, `no`) and
contractions carry the sentiment signal that a sequence model relies on.

## Models compared

| Model | Architecture |
|---|---|
| ANN baseline | `Embedding → Flatten → Dense(64) → Dense(1)` — order-blind control |
| SimpleRNN | `Embedding → SimpleRNN(64) → Dense(1)` |
| LSTM | `Embedding → LSTM(64) → Dense(1)` |
| Stacked LSTM | `Embedding → LSTM(64, return_sequences=True) → LSTM(32) → Dense(1)` |
| GRU | `Embedding → GRU(64) → Dense(1)` |

All recurrent models are trained with identical optimiser (Adam), batch size (64),
`EarlyStopping(patience=3, restore_best_weights=True)` and up to 15 epochs, so the comparison in
Task 7 is fair.

### RNN

A recurrent layer reads the sequence one token at a time, carrying a hidden state `h(t)` forward
with the **same weights reused at every time step** (weight sharing), so parameter count is
independent of sequence length — unlike the Flatten-based ANN baseline. In practice a plain
SimpleRNN suffers from **vanishing gradients**: its effective memory is only ~10-20 time steps,
which the notebook demonstrates directly with a `GradientTape`-based gradient-norm-per-time-step
plot (`plots/gradient_norms_simplernn.png`).

### LSTM

The LSTM adds a gated **cell state** (`forget`, `input`, `output` gates) that lets information
travel across many time steps through addition and element-wise gating rather than repeated
matrix multiplication, giving gradients a near-uninterrupted path backward in time. It has
exactly **4x** a SimpleRNN's parameter count (four independent weight sets) and, empirically,
clearly larger gradient norms at early time steps (`plots/gradient_norms_rnn_vs_lstm.png`).

### GRU

The GRU simplifies this into **two gates** (`update`, `reset`) with no separate cell state,
merging the LSTM's forget and input gates into one update gate. It uses roughly **three
quarters** of an LSTM's parameters at the same hidden size, trains faster, and in this notebook
reaches accuracy/F1/ROC-AUC close to the LSTM — see `plots/gradient_norms_all_cells.png` for the
full three-way gradient comparison.

## Results

![Results table](plots/results_table.png)

(Full table also saved as `plots/results_table.csv`; fill in after running `Kernel > Restart &
Run All`.)

![Gradient norms — SimpleRNN vs LSTM vs GRU](plots/gradient_norms_all_cells.png)

## Recommendation

See Task 7.6 in the notebook ("Which Recurrent Cell Should We Use?") for the full writeup. In
short: **GRU** is recommended as the default production choice for its accuracy-per-compute
trade-off (close to LSTM's accuracy, fewer parameters, faster training); **LSTM** is preferred
when maximum robustness on very long documents matters more than latency/cost. Two explicit
limitations of this whole approach: no pretrained embeddings/language-model knowledge, and
one-directional (left-to-right only) reading of the sequence.

## Repository contents

```
DL_PR5.ipynb              - main notebook (all 7 tasks)
DL_PR5.html                - exported, fully-run notebook (generate via nbconvert, see below)
requirements.txt
README.md
plots/
  length_distribution.png
  rnn_forward_heatmap.png
  training_curve_rnn.png
  confusion_matrix_simplernn.png
  training_curve_lstm.png
  gradient_norms_rnn_vs_lstm.png
  training_curve_stacked_lstm.png
  training_curve_gru.png
  training_curves_rnn_lstm_gru.png
  gradient_norms_all_cells.png
  sensitivity_units_lstm_gru.png
  results_table.png / results_table.csv
  roc_curves.png
  accuracy_by_length.png
  accuracy_vs_seqlen_rnn.png
  exploding_gradient_clipping.png
  gradient_norms_simplernn.png
```

## Exporting to HTML (for submission)

```bash
jupyter nbconvert --to html --execute DL_PR5.ipynb --output DL_PR5.html
```

## Video

5-10 min screen + webcam recording explaining: order-blindness vs sequence awareness, the RNN
equation and weight sharing, the four RNN types, BPTT and gradient products, vanishing vs
exploding gradients, LSTM gates and the cell state, GRU update/reset gates, and the final
recommendation, with a live `predict_sentiment()` demo.

**Video link:** _paste your Google Drive (anyone-with-link) or unlisted YouTube URL here_

## Tools used

Python 3, TensorFlow/Keras, scikit-learn, pandas, NumPy, matplotlib, seaborn, Jupyter Notebook.

## Citation

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word
Vectors for Sentiment Analysis.* ACL 2011, Stanford AI Lab. Dataset mirrored on Kaggle by
lakshmi25npathi, used here for research/educational purposes.
