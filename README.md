# Grokking modular addition: mechanism and structured holdouts

A one-layer transformer trained on `(a + b) mod 113` fits its training set within 200 updates and only
generalizes thousands of updates later (grokking). This repository

1. reproduces grokking and the Fourier ("clock") mechanism of Nanda et al. (2023), from scratch,
2. re-tests that mechanism with frequency, neuron and logit ablations, including the paper's
   restricted / excluded loss, and
3. extends it with structured holdouts: models trained without a whole *kind* of pair (wraparound sums,
   pairs with a > b, one answer, or some numbers in the first slot) and tested on exactly that kind.

Part 3 is the original part. We did not find these holdouts in prior work (see [Prior work](#prior-work)), though
that does not rule out earlier studies.

Every number below is in a JSON file under [`results/legacy-2026-11/`](results/legacy-2026-11) produced by
[`scripts/reproduce_legacy.sh`](scripts/reproduce_legacy.sh). "Update n" means the model after n optimizer
updates. Unless stated otherwise, accuracies are on all 12,769 pairs or on the named subset.

## Summary of results (3 seeds per structured split, after 20,001 updates)

| Trained without | Held-out pairs of the trained kind | The held-out kind | What the extra measurements show |
|---|---|---|---|
| nothing (random 30%) | 100% (3/3) | n/a | test ≥ 99% at 4,501 / 6,601 / 6,901 updates |
| 20 numbers in the first slot | 100% | 100% (3/3) | per-frequency phases on held-out pairs as accurate as on trained pairs |
| wraparound sums (only a + b < 113) | 96.5-97.9% | 0-0.06% | predicts exactly 112 on 97.5%, 100% and 44.0% of wraparound pairs (≥ 100 on 98.3%, 100%, 89.2%); ordered (line-like) embedding; label-imbalance confound not yet controlled |
| pairs with a > b (only a ≤ b) | 99.9-100% | 27-44% | not a lookup table: a nearest-training-pair baseline agrees with the model on only 8-13% of pairs; most key frequencies keep the correct phase, one or two break |
| one answer c₀ as a label | 100% | 0% (3/3) | hidden states still encode the right phase; c₀'s readout row never acquires Fourier structure. Rebuilding that row from a Fourier fit to the other 112 rows: 100% (3/3), no new data |

## Part 1: Reproduction

![training curves](figures/main_curve.png)

Setup (following Nanda et al.): 1 layer, d_model 128, 4 heads, MLP width 512, ReLU, no LayerNorm, untied
embeddings, 226,688 parameters; full-batch AdamW (lr 1e-3, weight decay 1.0, betas 0.9/0.98, 10-update linear
warm-up) on a random 30% (3,830) of the 12,769 pairs; float64 loss on CPU. Two small differences from the
released code: our unembedding has 113 rows (theirs 114), and `W_out` is initialized with std 1/√512 (theirs
1/√128).

| Run (seed 0) | train acc ≥ 99% | test acc ≥ 99% | test acc at end |
|---|---|---|---|
| paper initialization | 200 updates | 4,501 | 100% (40,001 updates) |
| PyTorch default initialization | 400 | 39,101 | 100% (40,001) |
| paper init, weight decay 0 | 200 | never | 8.5% (20,001) |

### Initialization

PyTorch's default initialization changes every parameter tensor. The token and position embeddings are 11.4× and 11.8× larger, every attention, MLP and unembedding matrix is 0.54-0.58× smaller,
and the MLP biases are nonzero ([`init_and_provenance.json`](results/legacy-2026-11/init_and_provenance.json)).
So the 9× delay compares two complete initialization schemes with one seed each. It does not show that
embedding scale causes the delay. That is consistent with the Omnigrok account (larger initial norm, slower
grokking; Liu et al. 2022), but the isolated control (`experiments/embed_scale.json`: only the token embedding
scaled by 1, 2, 4, 8 or 11.4, three seeds) has not been run yet.

![init comparison](figures/compare_init.png)

### Weight decay 0

With one seed, the model fits the training set, its parameter norm grows to 70.9 (the decayed run
ends at 30.2), and test accuracy stays at 8.5% through 20,001 updates.

## Part 2: Mechanism

### Fourier features

Writing the token embedding in the real Fourier basis over 0..112, four frequencies,
k = 16, 19, 49, 56, hold 94.8% of its squared norm, and the same four hold 98.1% of the unembedding's. Each
frequency's cosine and sine parts carry nearly equal energy, so every number sits on four circles. The key set is
selected by a fixed rule (energy share above 5/56) on the final model.

![Fourier spectrum](figures/main_fourier_embed.png)

### Over training

The share of the embedding in those four frequencies rises from 7.5% after 1 update to 18%
(1,001), 42% (4,001) and 94% (10,001). By update 1,001 they are already the four largest. Because the key set is taken from the final model, this curve is retrospective.

![Fourier over training](figures/main_fourier_over_training.png)

### Neurons

Every one of the 512 MLP neurons has a key frequency as its *dominant* frequency (the frequency
explaining the largest share of its centered activation variance over all (a, b)). A dominant frequency does not
imply specialization, so we report how strong it is: the median neuron has 96% of its variance in its dominant
frequency, 417 neurons exceed 85% (Nanda et al. report 433/512 at this threshold, with a slightly different
variance measure), and 10% of neurons are below 54%.

![neuron specialisation](figures/main_neuron_specialisation.png)

### Ablations

Accuracy on all pairs (chance 0.9%):

| Edit | Accuracy |
|---|---|
| embedding keeps only frequencies {16, 19, 49, 56} and the constant | 99.9% |
| the same without the constant | 99.9% |
| embedding loses those four frequencies (constant and all others kept) | 1.0% |
| control: embedding loses 4 random other frequencies (10 draws) | 100% in every draw |
| embedding loses one key frequency (16 / 19 / 49 / 56) | 29.5% / 55.1% / 32.7% / 54.6% |
| neurons dominant in frequency 16 / 19 / 49 / 56, mean-ablated | 92.1% / 91.0% / 98.1% / 99.9% |
| the same neurons, zero-ablated | 36.3% / 90.3% / 42.1% / 78.8% |
| all neurons mean-ablated | 4.5% |

Mean ablation (each neuron replaced by its average activation; the MLP output bias is kept) is the fairer test,
because a ReLU neuron's average is not zero. Zero ablation overstated the damage from removing a frequency's
neurons several-fold. Removing any single frequency's neurons leaves the model largely working; the embedding
ablations, not the neuron ablations, are the evidence that the four frequencies are necessary.

![ablations](figures/main_ablations.png)

### Logits

Following Nanda et al., we write the logit table in the 2-D Fourier basis over (a, b), separately
for each output c:

- *Restricted* logits keep only the per-c constant and the components along cos(w_k(a+b)) and sin(w_k(a+b)) for
  the four key frequencies. Loss on all pairs: 6.8 × 10⁻⁸ (full model: 2.5 × 10⁻⁷), accuracy 100%. They retain
  98.3% of the variance of the logits (each input's logits centered over c).
- *Excluded* logits remove exactly those components. Loss on the training pairs: 7.7, accuracy 1.7%.
- A stricter check of our own: projecting the entire logit tensor onto the 8 patterns cos/sin(w_k(a+b−c)) (8
  numbers in total, one coefficient per pattern) keeps 93.5% of the centered variance and gets 100% accuracy; the
  remainder gets 0%.

### Progress measures

With the final model's key frequencies, the restricted loss already falls to 2.1, 0.91 and
0.26 at updates 1,001, 2,001 and 3,001, while the test loss is 20.3, 17.4 and 11.4. Over the same window the
excluded training loss rises from 0.06 to 4.6 (10.2 at 4,001). The Fourier components that will form the final
solution develop well before test accuracy moves, and the training fit stops being explainable without them. This
is a retrospective diagnostic. If the key set is instead re-selected from the embedding at each checkpoint, no
frequency passes the threshold before update 3,001, so these curves cannot predict grokking in advance.

![progress measures](figures/main_progress_measures.png)

## Part 3: Structured holdouts

A random split cannot separate a general rule from interpolation between nearby training pairs. Each structured
split removes one kind of pair from training, then tests on all pairs of that kind
([`ood.json`](results/legacy-2026-11/ood.json)). Every split trains on 3,830 pairs, the same number as the random
split, drawn from its allowed pool; the rest of the pool is the "trained kind" test set. Seeds 0, 1, 2 set both
the initialization and which pairs are drawn (separate model / data seeds: `experiments/seed_separation.json`,
not run yet). Runs used 20,001 updates; the random seed-0 baseline is the 40k-update run, evaluated at 20,001.

To check mechanism as well as accuracy, we measure phase coherence for each key frequency k. A clock-style
readout satisfies Σ_c L_c e^{i w_k c} ≈ r e^{i w_k (a+b)}, so we report the mean of cos(phase error) over a set of
pairs (1 = exact phase, ≈0 = unrelated). On the trained kind of pairs it is 0.90-1.00 for every key frequency of
every grokked model, with one exception (frequency 21 in a ≤ b seed 2: 0.01 on all pairs, i.e. unused).

![summary](figures/ood_summary.png)

![answer maps](figures/ood_answer_maps.png)

### First slot (20 numbers never appear as `a`): 100%

All three seeds get every held-out pair right, reaching 99% about 100 updates after the trained kind does. Phase
coherence on held-out pairs matches the trained pairs to within 0.003 for every key frequency. The numbers still
appear as `b`, so their embeddings are trained, and the computation applied to the first slot carries over. This
is consistent with a position-independent clock, but it is behavioural and phase-level evidence, not a full
circuit analysis.

### No wraparound (only a + b < 113): 0% on wraparound pairs

| seed | 0 | 1 | 2 |
|---|---|---|---|
| trained-kind accuracy | 96.5% | 97.2% | 97.9% |
| wraparound pairs predicted as exactly 112 | 97.5% | 100% | 44.0% |
| predicted ≥ 100 | 98.3% | 100% | 89.2% |
| trained-kind accuracy for sums 0-19 | 48.8% | 50.6% | 67.1% |

On wraparound pairs, the model's prediction is close to `min(a + b, 112)`, i.e. saturating addition, in two
seeds. The embeddings are ordered: the first principal component is monotone in the token value
(|Spearman ρ| = 0.96 / 0.94 / 0.89), and the two ends of the number range lie 8.6 / 6.7 / 12.1 times the average
neighbour spacing apart, whereas in normally trained models they are adjacent (0.97-1.0×, a closed loop).

These measurements do not establish a number-line algorithm, and two observations point to the data distribution:

- In this pool, label c occurs in c + 1 pairs, so training labels correlate 0.98 with their value and large
  answers dominate. Saturating addition and a bias toward frequent large labels make the same prediction (112) for
  every wraparound pair, because every wraparound sum exceeds 112.
- On wraparound pairs the prediction barely depends on the input (correlation between the expected answer and
  a + b: 0.12 / 0.16 / −0.15), and inside the pool the model is worst on small sums (49-67%), where labels are
  rarest, although these are the easiest sums for a number line.

The label-balance controls (`experiments/nowrap_controls.json`) have not been run yet.

### Only a ≤ b: 27-44% on a > b

| seed | 0 | 1 | 2 |
|---|---|---|---|
| accuracy on a > b | 44.2% | 29.7% | 27.4% |
| nearest-training-pair baseline | 27.9% | 28.1% | 24.8% |
| model agrees with that baseline | 13.4% | 9.1% | 7.7% |
| share of errors at the 5 most common offsets | 76% | 94% | 100% |

Accuracy is highest next to the diagonal (|a − b| < 10: 95% / 74% / 91%), but the model is not looking up
the nearest training pair. Errors fall on a handful of fixed offsets, and on a > b pairs most key frequencies keep
the correct phase (coherence ≥ 0.99 for 29 and 51; 42 and 54; 4 and 46), while one or two break: frequency 1 drops
to 0.17 / −0.08 / 0.12 in all three seeds, and frequency 38 to 0.72 in seed 0. A clock in which some frequency
components are position-asymmetric fits this better than a table. Why frequency 1 is the one that fails is open.

### One answer c₀ never a label: 0%, recoverable

| | held-out answer c₀ | all other pairs |
|---|---|---|
| trained model | 0% (3/3) | 100% |
| c₀'s readout row rebuilt from a Fourier fit to the other 112 rows | 100% (3/3) | 100% |
| control: average of rows c₀ ± 1 | 0% | 100% |
| control: random rows with the average row norm (10 per seed) | 0% | 100% |
| control: fit with random non-key frequencies (10 per seed) | 0% | 100% |

The repair fits each column of the unembedding W_U, over the 112 trained answers, as a constant plus cos/sin of
the run's key frequencies (R² 0.982-0.993), and evaluates the fit at c₀. Validating the same procedure on answers
whose real rows are known (leave-one-out, 20 per seed) recovers rows with cosine 0.96-1.00 to the real ones and
100% accuracy on their pairs. Choosing the frequencies from the unembedding instead of the embedding gives the
same result. The neighbour average fails because, for a wave of frequency k, the mean of the c₀ ± 1 values is
cos(2πk/113) times the value at c₀; this shrinks every component and flips the sign of those with k > 28.

What happens to the row ([`figures/ood_answer_row.png`](figures/ood_answer_row.png)):

- On the 113 pairs summing to c₀, the hidden state still encodes the correct phase (coherence
  0.97-1.00 per key frequency, computed without c₀'s own logit).
- c₀ only ever appears as a wrong answer. Its row receives a gradient of norm ~10⁻² at first,
  which falls to ~10⁻¹⁴ by update 1,001 (mean predicted probability of c₀ ~10⁻¹⁵).
- From then on the row shrinks at exactly the rate of decoupled weight decay alone, (1 −
  lr·λ) per update, staying 1.14-1.17× above the pure-decay curve, to 2 × 10⁻⁹ of an average row's norm by
  update 20,001 (seeds 1, 2, where the gradient underflows to exactly 0). In seed 0 a gradient of ~10⁻¹⁴ persists
  and the row levels off at 6 × 10⁻⁷ of an average row's norm after about update 15,000.
- Through update 12,001 the row keeps pointing in its initial random direction (cosine
  0.96-0.98 with the first checkpoint). It never acquires the Fourier structure the other rows have.

So weight decay explains why the row ends up near zero, but not why c₀ is never predicted: a random row of normal
size also gives 0%. What is missing is the clock-structured row that only positive examples would have trained.
The planned controls (`experiments/answer_row.json`: per-update tracking; weight decay removed from W_U[c₀] alone;
weight decay 0) test this directly and have not been run yet.

![OOD curves](figures/ood_curves.png)

## Prior work

- Grokking: Power et al. (2022). The clock mechanism and progress measures: Nanda et al. (2023). Alternative
  algorithms for the same task ("pizza"): Zhong et al. (2023). Initialization scale and grokking delay: Liu et al.
  (2022), Lyu et al. (2023). Frequency selection at initialization: He et al. (2026).
- Holding out *variables* from a sequence position in a two-layer compositional-arithmetic transformer: Exoo et
  al. (2026). This is the closest design we found to the first-slot holdout. We found no prior study of the
  wraparound, commutativity or held-out-answer splits on grokked modular addition.
- Classifier rows of rare classes collapsing under imbalance ("minority collapse"): Fang et al. (2021). Their
  analysis covers rare classes, not classes absent from training, so it is related to, but not the same as, the
  held-out-answer result.

If you know of earlier work on these holdouts, please open an issue.

## Reproducing

```bash
uv sync                                   # Python 3.12, torch 2.15 (Linux: CPU-only wheel, see pyproject.toml)
uv run pytest                             # 78 tests, ~10 s
```

Without uv: `pip install -e .` (on Linux, first `pip install "torch>=2.15,<2.16" --index-url
https://download.pytorch.org/whl/cpu` to avoid CUDA wheels).

From scratch (CPU; timings on a 15-core laptop):

```bash
uv run grokking train --run main --steps 40000              # ~13 min
uv run grokking train --run pytorch-init --init pytorch --steps 40000
uv run grokking train --run wd0 --wd 0 --steps 20000
scripts/run_batch.sh experiments/structured.json -j 15      # 15 runs x 20k updates, ~1 h at 15 parallel
```

Every run writes `runs/<run>/config.json` (the full configuration, a hash of it, code version, software and
hardware) before training. Analyses rebuild data and models from that file only, reject checkpoints whose hash
does not match, and refuse to overwrite an existing run unless `--overwrite` is given.

Regenerating every figure and result file from the trained runs takes about 15 seconds:

```bash
scripts/reproduce_legacy.sh               # runs/ from the original Nov 2026 training
```

The original runs were trained before configs existed. Their configs were rebuilt by
`scripts/write_legacy_configs.py`, and every rebuilt configuration was verified exactly: every checkpoint
reproduces its logged test accuracy, and replaying the first update from the rebuilt initialization and data
reproduces the first checkpoint bit for bit (`init_and_provenance.json`). That loop saved "step s" after s + 1
updates, which is why updates are counted as 4,501, 20,001 and so on.

| Path | Contents |
|---|---|
| `src/grokking/config.py`, `runs.py` | run configuration, provenance, safe checkpoint loading |
| `src/grokking/data.py` | all pairs, the random split and the four structured splits |
| `src/grokking/model.py` | the transformer (any modulus), paper initialization |
| `src/grokking/train.py` | training with exact step accounting, incremental metrics, answer-row tracking |
| `src/grokking/fourier.py` | Fourier basis (odd or even p), key frequencies, neuron dominant frequencies |
| `src/grokking/ablate.py` | frequency, neuron (zero / mean) and logit ablations, Nanda restricted / excluded loss |
| `src/grokking/ood.py` | structured-holdout analysis, phase coherence, readout repair and its controls |
| `experiments/*.json` | experiment manifests (the legacy batch and the planned controls) |
| `results/` | small, tracked JSON results and per-seed metrics with provenance |
| `tests/` | unit and integration tests |

## Limitations

- One architecture and modulus (113), one training-set size, 3 seeds per structured split; the init and
  weight-decay comparisons have one seed each.
- Key frequencies are chosen from final models, so frequency-based measures over training are retrospective.
- Model and data seeds are equal in all completed runs, so their effects are not yet separated.
- Several explanations in Part 3 are the best fit to the measurements, not established mechanisms: saturating
  addition vs label imbalance (no wraparound), and position-asymmetric frequency components (a ≤ b).

## References

- Power, Burda, Edwards, Babuschkin, Misra (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177
- Nanda, Chan, Lieberum, Smith, Steinhardt (2023). *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR. arXiv:2301.05217
- Liu, Michaud, Tegmark (2022). *Omnigrok: Grokking Beyond Algorithmic Data.* arXiv:2210.01117
- Zhong, Liu, Tegmark, Andreas (2023). *The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks.* NeurIPS. arXiv:2306.17844
- Lyu, Jin, Li, Du, Lee, Hu (2023). *Dichotomy of Early and Late Phase Implicit Biases Can Provably Induce Grokking.* arXiv:2311.18817
- Fang, He, Long, Su (2021). *Exploring Deep Neural Networks via Layer-Peeled Model: Minority Collapse in Imbalanced Training.* PNAS. arXiv:2101.12699
- He et al. (2026). *On the Mechanism and Dynamics of Modular Addition: Fourier Features, Lottery Ticket, and Grokking.* arXiv:2602.16849
- Exoo, Bietti, Sous (2026). *Assign and Add: A Mechanistic Study of Compositional Arithmetic.* arXiv:2605.31497
