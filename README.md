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

Every number below is in a JSON file. Results from the original November 2026 runs are under
[`results/legacy-2026-11/`](results/legacy-2026-11) (produced by
[`scripts/reproduce_legacy.sh`](scripts/reproduce_legacy.sh)), and results from the December 2026 control runs
are under [`results/controls-2026-12/`](results/controls-2026-12) (produced by
[`scripts/reproduce_controls.sh`](scripts/reproduce_controls.sh)). "Update n" means the model after n optimizer
updates. The November runs were evaluated after 1, 101, ..., 20,001 updates and the December runs after 0, 100,
..., 20,000, so the same event can appear one update apart in the two sets. Unless stated otherwise, accuracies are
on all 12,769 pairs or on the named subset. Every seed is reported separately; "not within N updates" means the
run stopped at N, not that the model could never get there.

## Summary of results (3 seeds per structured split, after 20,001 updates)

| Trained without | Held-out pairs of the trained kind | The held-out kind | What the extra measurements show |
|---|---|---|---|
| nothing (random 30%) | 100% (3/3) | n/a | test ≥ 99% at 4,501 / 6,601 / 6,901 updates |
| 20 numbers in the first slot | 100% | 100% (3/3) | per-frequency phases on held-out pairs as accurate as on trained pairs |
| wraparound sums (only a + b < 113) | 96.5-97.9% | 0-0.06% | predicts exactly 112 on 97.5%, 100% and 44.0% of wraparound pairs (≥ 100 on 98.3%, 100%, 89.2%); ordered (line-like) embedding; balancing the labels (class-weighted loss, or at most 41 pairs per label) still gives below 0.04% in all 6 runs and mostly 112 |
| pairs with a > b (only a ≤ b) | 99.9-100% | 27-44% | does not follow the nearest-training-pair baseline we tested (agreement with the model on only 8-13% of pairs); most key frequencies keep the correct phase, one or two break |
| one answer c₀ as a label | 100% | 0% (3/3) | hidden states still encode the right phase; c₀'s readout row has no Fourier structure after 20,001 updates. Rebuilding that row from a Fourier fit to the other 112 rows: 100% (3/3), no new data. Exempting the row from weight decay keeps it full size but still gives 0% (3/3) |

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
| paper init, weight decay 0 | 200 | not within 20,001 | 8.5% (20,001) |

### Initialization

PyTorch's default initialization changes every parameter tensor. The token and position embeddings are 11.4× and 11.8× larger, every attention, MLP and unembedding matrix is 0.54-0.58× smaller,
and the MLP biases are nonzero ([`init_and_provenance.json`](results/legacy-2026-11/init_and_provenance.json)).
So the 9× delay compares two complete initialization schemes with one seed each.

The isolated control ([`experiments/embed_scale.json`](experiments/embed_scale.json),
[`escale.json`](results/controls-2026-12/escale.json)) keeps the paper initialization and multiplies only the
token embedding at initialization, with 3 seeds per scale and 40,000 updates. Updates until test accuracy ≥ 99%:

| token embedding × | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 1 | 4,500 | 6,600 | 6,900 |
| 2 | 5,500 | 7,100 | 7,200 |
| 4 | 8,000 | 6,800 | 9,600 |
| 8 | 9,300 | 13,500 | 8,500 |
| 11.4 | 12,700 | 14,000 | 12,300 |

Every run reaches 100% test accuracy, and every run fits the training set within 200 updates. A larger embedding
delays generalization, roughly monotonically in scale, which is consistent with the Omnigrok account (larger initial
norm, slower grokking; Liu et al. 2022). At 11.4× the delay is 1.8-2.8× the same seed's 1× run, far less than the
8.7× (4,501 vs 39,101 updates) of the full PyTorch default initialization (one seed). Scaling the token embedding
by itself therefore produces a much smaller delay than the full scheme. This is not a decomposition of the 8.7×: the
other changes in the PyTorch scheme (smaller matrices, nonzero biases, larger position embedding) were not varied, alone
or together with the embedding scale, so how much each contributes, and how they interact, is not known. The 1× runs reproduce the November random-split runs with the same seeds: their training
losses are bit-identical at every common logged step (401, 201 and 201 steps for seeds 0, 1, 2).

![init comparison](figures/compare_init.png)

![embedding scale](figures/controls_embed_scale.png)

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
split, drawn from its allowed pool; the rest of the pool is the "trained kind" test set. In the November runs,
seeds 0, 1, 2 set both the initialization and which pairs are drawn. The December runs
([`experiments/seed_separation.json`](experiments/seed_separation.json)) vary one while holding the other fixed for
the first-slot and a ≤ b splits ([`seeds.json`](results/controls-2026-12/seeds.json)). The November runs used
20,001 updates and the December runs 20,000; the random seed-0 baseline is the 40k-update run, evaluated at 20,001.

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
circuit analysis. With the data seed fixed at 0 and model seeds 1, 2, or the model seed fixed at 0 and data seeds 1,
2, all four December runs also get 100% on the held-out numbers (99% after 3,800, 9,300, 2,200 and 1,800 updates).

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

These measurements do not establish a number-line algorithm. In this pool, label c occurs in c + 1 pairs, so
training labels correlate 0.98 with their value and large answers dominate. Saturating addition and a bias toward
frequent large labels make the same prediction (112) for every wraparound pair, because every wraparound sum exceeds
112. On wraparound pairs the prediction also barely depends on the input (correlation between the expected answer
and a + b: 0.12 / 0.16 / −0.15), and inside the pool the model is worst on small sums (49-67%), where labels are
rarest.

Label-balance controls ([`experiments/nowrap_controls.json`](experiments/nowrap_controls.json),
[`nowrap.json`](results/controls-2026-12/nowrap.json), 20,000 updates, 3 seeds each). A fully balanced set without
replacement can hold at most one pair for label 0, since (0, 0) is its only pair, so exact balance over all 113
labels allows only 113 pairs. The controls therefore separate weighting, balance and size:

| condition | training pairs | seed | held-out a + b < 113 | wraparound accuracy | wraparound answered 112 |
|---|---|---|---|---|---|
| original (November) | 3,830 | 0 / 1 / 2 | 96.5 / 97.2 / 97.9% | 0.06 / 0 / 0% | 97.5 / 100 / 44.0% |
| same pairs, class-weighted loss | 3,830 | 0 / 1 / 2 | 99.2 / 98.0 / 99.8% | 0 / 0 / 0% | 90.0 / 97.2 / 39.5% |
| at most 41 pairs per label | 3,813 | 0 / 1 / 2 | 96.3 / 93.9 / 95.4% | 0.03 / 0 / 0% | 97.6 / 100 / 92.5% |
| exactly 1 pair per label | 113 | 0 / 1 / 2 | 0.8 / 0.6 / 0.7% | 0.5 / 0.4 / 0.5% | 0.3 / 0.9 / 3.7% |
| 113 uniformly drawn pairs (size control) | 113 | 0 / 1 / 2 | 0.9 / 0.7 / 0.5% | 0.4 / 0.3 / 0.5% | 2.0 / 2.3 / 2.5% |

The class-weighted loss gives each label equal total weight on the original pairs, so it changes the label
distribution without changing which pairs are seen (under full-batch training this is exactly equivalent to
oversampling rare labels, which a test checks). The 41-per-label cap keeps 3,813 pairs and changes the mix of sums
(mean a + b 65.2 instead of 74.2-74.8). In seed 2 the class-weighted model spreads its wraparound answers over 108-112 (112:
39.5%, 111: 29.0%, 109: 17.9%, 110: 12.2%). The uniform 113-pair draws cover only 64-67 of the 113 labels. The
original seed 1 and 2 training sets lack label 0 (112 of 113 labels present).

So, at about 3,800 training pairs, balancing the label distribution, by weighting or by subsampling, did not change
the result in these runs: wraparound accuracy stays below 0.04% in all six runs (0% in five; 2 of 6,328 pairs in
the seed-0 capped run), and wraparound pairs are still answered with 112 or an
answer just below it (≥ 100 on 100 / 100 / 100% with the weighted loss, 98.3 / 100 / 94.3% with the cap). Label
imbalance is therefore not necessary for the 112 answers under the tested conditions. This does not rule out every
influence of the label distribution (for example on which answers just below 112 appear, or at other training-set
sizes). The
113-pair conditions do not test the question: with either 113 balanced or 113 uniform pairs the models memorize the
training set within 100 updates and reach under 1% on held-out in-range pairs within 20,000 updates, so the effect of
perfect balance cannot be separated from the effect of the small size.

![no-wraparound controls](figures/controls_nowrap.png)

### Only a ≤ b: 27-44% on a > b

| seed | 0 | 1 | 2 |
|---|---|---|---|
| accuracy on a > b | 44.2% | 29.7% | 27.4% |
| nearest-training-pair baseline | 27.9% | 28.1% | 24.8% |
| model agrees with that baseline | 13.4% | 9.1% | 7.7% |
| share of errors at the 5 most common offsets | 76% | 94% | 100% |

Accuracy is highest next to the diagonal (|a − b| < 10: 95% / 74% / 91%), but the model does not behave like the
nearest-training-pair lookup we tested (it agrees with that baseline on only 13% / 9% / 8% of a > b pairs). Other
lookup-like mechanisms were not tested. Errors fall on a handful of fixed offsets, and on a > b pairs most key frequencies keep
the correct phase (coherence ≥ 0.99 for 29 and 51; 42 and 54; 4 and 46), while one or two break: frequency 1 drops
to 0.17 / −0.08 / 0.12 in all three seeds, and frequency 38 to 0.72 in seed 0. A clock in which some frequency
components are position-asymmetric fits this better than the nearest-pair lookup. Why frequency 1 is the one that fails is open.

Separating the seeds (December runs, 20,000 updates; each value is one run):

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| data seed 0, model seed varied | 44.2% | 37.5% | 44.2% |
| model seed 0, data seed varied | 44.2% | 49.2% | 27.2% |

The (0, 0) entry is the November seed-0 run. Over the 7 distinct runs the a > b accuracy ranges from 27.2% to
49.2%. Changing the data seed moved it more here (27.2-49.2%) than changing the model seed (37.5-44.2%), and both
change it. All seven models reach ≥ 99.85% on held-out a ≤ b
pairs, and frequency 1 is a key frequency in every one of them. Three values per factor do not support a claim about
which seed matters more.

![seed separation](figures/controls_seeds.png)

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
  0.96-0.98 with the first checkpoint). By update 20,001 it has not acquired the Fourier structure the other rows
  have.

![OOD curves](figures/ood_curves.png)

#### Controls for the answer row

The December runs ([`experiments/answer_row.json`](experiments/answer_row.json),
[`answer.json`](results/controls-2026-12/answer.json), 20,000 updates, the same seeds and c₀ = 1, 80, 54) separate
the row's size, its direction, its Fourier structure, and what positive examples do. Two measures of
structure are used: the cosine between the row and the Fourier fit from the other 112 rows, and the share of the
row's squared norm inside the span of the fit's coefficient vectors (a random vector has 0.086 for seed 0's 11
dimensions and 0.055 for the 7 of seeds 1 and 2; the trained rows of the other answers have 0.988-0.995).

Training-time controls:

| condition | seed | c₀ accuracy | row norm / mean row | cosine to the fit | span share | cosine to initial row |
|---|---|---|---|---|---|---|
| standard, tracked (metrics every 100 updates, checkpoints every 500) | 0 / 1 / 2 | 0 / 0 / 0% | 6.1e-7 / 2.33e-9 / 2.25e-9 | 0.020 / 0.000 / 0.015 | 0.183 / 0.054 / 0.015 | −0.07 / 0.25 / 0.24 |
| no weight decay on W_U[c₀] only | 0 / 1 / 2 | 0 / 0 / 0% | 1.03 / 1.12 / 1.10 | 0.055 / 0.028 / 0.068 | 0.081 / 0.036 / 0.020 | 0.976 / 0.979 / 0.981 |
| weight decay 0 everywhere | 0 / 1 / 2 | 0 / 0 / 0% | n/a | n/a | n/a | n/a |

The tracked standard runs reproduce the November runs (same row ratios; test ≥ 99% at 2,800 / 7,300 / 7,100 vs
2,801 / 7,301 / 7,101 updates). Exempting only c₀'s row from weight decay keeps it at normal size, but it stays almost
exactly at its random initial direction, with no more Fourier structure than a random vector, and no c₀ pair is
predicted correctly; the rest of the model generalizes as usual (test ≥ 99% at 2,700 / 7,200 / 6,800). So weight decay is why
the standard row shrinks to near zero, but it is not why c₀ fails. With weight decay 0 everywhere, the models fit the
training set but reach only 13.9 / 1.5 / 5.8% on held-out non-c₀ pairs within 20,000 updates, so they have no key
frequencies and do not test the row question.

Interventions on the frozen November models (only row c₀ is changed; everything else is the trained network):

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| trained row's own direction scaled to 0.25-8× the mean row norm | 0% at every scale | 0% | 0% |
| Fourier-fit direction: smallest tested norm giving 100% on c₀ pairs | 0.7× | 0.9× | 0.95× |
| Fourier-fit direction at 1.5× norm: accuracy on all other pairs | 100% | 92.9% | 91.8% |
| sampled directions at the fit's norm: smallest tested cosine to the fit giving 100% (mean of 10 random draws) | 0.7 | 0.9 | 0.95 (97.6% at 0.9) |

(In the no-decay run for seed 0, the row's own direction scaled to 8× gets 17.7% of c₀ pairs while the other pairs
drop to 93.4%; at ≤ 4× it gets 0%.) Size alone does nothing; a row along the fit works once it is about as large
as the other rows; and, among rows of the fit's norm built by mixing the fit with a random direction, only those
with cosine ≥ 0.7-0.95 to the fit (depending on the seed) work in every draw. That threshold describes this sampled
family, not every possible working row: the row-only training below finds working rows in seed 2 with cosine
0.56-0.74 to the fit and a larger norm.

Positive supervision, tested on the row alone: the rest of the frozen network is fixed and only row c₀ is trained,
with the same AdamW settings (lr 1e-3, weight decay 1.0) for 3,000 updates, on the original training pairs plus k
pairs with answer c₀. Accuracy is measured on the 113 − k c₀ pairs that were not used (for k = 113, on all 113,
which is training accuracy).

| start, k | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| trained row, k = 0 (negatives only) | 0%, row stays ~0 | 0% | 0% |
| Fourier-fit row, k = 0 | 0%: direction kept (cosine 1.00) but norm decays to 0.05× | 0% | 0% |
| random row of mean norm, k = 0 | 0%, norm 0.05× | 0% | 0% |
| trained row, k = 1 (3 draws) | 100 / 100 / 100% | 100 / 100 / 100% | 62 / 73 / 84% |
| trained row, k = 3, 10, 30 (3 draws each) and 113 | 100% in every draw | 100% | 100% |

Under this procedure, training on negatives only did not build the structure, and it erased a correct starting row,
because negatives only push the logit down while weight decay shrinks the row. One to three positive pairs were
sufficient for the frozen network's row to classify the other c₀ pairs. Positive examples are not necessary for a
working row in general: the Fourier reconstruction above reaches 100% (3/3) without any c₀ example. The learned rows in seeds 0 and 1 lie close to the Fourier fit (cosine 0.90-0.98). In seed 2 they reach
100% with cosine only 0.56-0.74 and 1.8-2.8× the mean row norm, so the Fourier fit is one sufficient readout, not
the only one. The no-decay models give the same pattern (seed 2, k = 1: 51 / 67 / 72%; one of the three seed-2
k = 3 draws 98%, the rest 100%). This shows what the trained features
allow; it does not show that full training would learn c₀ from one or three examples, which was not tested.

![answer row controls](figures/controls_answer_row.png)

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
uv run pytest                             # all tests, about 30 s on a laptop CPU
```

Without uv: `pip install -e .` (on Linux, first `pip install "torch>=2.15,<2.16" --index-url
https://download.pytorch.org/whl/cpu` to avoid CUDA wheels).

From scratch (CPU; timings on a 15-core laptop):

Every update count in a fresh run is exact: a run with `--steps 20000` ends with the model after 20,000 updates.

```bash
uv run grokking train --run main --steps 40000              # ~13 min
uv run grokking train --run pytorch-init --init pytorch --steps 40000
uv run grokking train --run wd0 --wd 0 --steps 20000
scripts/run_batch.sh experiments/structured.json -j 15      # 15 runs x 20k updates, ~1 h at 15 parallel
scripts/run_batch.sh experiments/answer_row.json -j 3       # December controls: 9 runs x 20k
scripts/run_batch.sh experiments/nowrap_controls.json -j 2  # 12 runs x 20k
scripts/run_batch.sh experiments/seed_separation.json -j 2  # 8 runs x 20k
scripts/run_batch.sh experiments/embed_scale.json -j 8      # 15 runs x 40k
```

On the 15-core laptop the four control batches together took about 2 h 52 min, run in parallel. `run_batch.sh --root
DIR` writes runs to another directory; it starts each run as a separate process and exits non-zero if any run
fails or cannot be started.

Analysing freshly trained runs (writes to `results/fresh/`, which is not tracked, so the published results are not
overwritten):

```bash
scripts/reproduce_fresh.sh                # main, pytorch-init, wd0 and experiments/structured.json; final checkpoints
scripts/reproduce_controls.sh             # the four control manifests (about 5-10 min, mostly the row retraining)
```

`tests/test_fresh_workflow.py` runs this whole sequence on toy-sized models in about 20 seconds.

Every run writes `runs/<run>/config.json` (the full configuration, a hash of it, code version, software and
hardware) before training. Analyses rebuild data and models from that file only, reject checkpoints whose hash
does not match or whose stored update count differs from the one requested, and refuse to overwrite an existing run
unless `--overwrite` is given. The hash covers the scientific configuration (data, model, optimizer, schedule,
seeds), not the execution environment: the same hash on a different PyTorch version, CPU, thread count or BLAS
library can give numerically different weights, because floating-point reductions are not bit-reproducible across
them. The environment is recorded next to the hash (`provenance` in `config.json`) but is not part of it. The
bit-identical checks in this README were made on one machine with one software stack. Some commit identifiers recorded in
`config.json` and the result files name commits of the original working history; [`results/COMMIT_MAP.md`](results/COMMIT_MAP.md)
lists their counterparts in this repository and how to check that the code is identical.

Regenerating the tracked results from the original runs (needs their checkpoints, which are not in the repository):

```bash
scripts/reproduce_legacy.sh               # the Nov 2026 runs -> results/legacy-2026-11/ (about 15 s)
scripts/reproduce_controls.sh             # the Dec 2026 runs -> results/controls-2026-12/ (about 5-10 min)
```

`reproduce_legacy.sh` is only for the original November runs: it evaluates the structured holdouts at 20,001
updates, which exists only under their step convention. Use `reproduce_fresh.sh` for runs trained with the current
code.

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
| `src/grokking/controls.py` | analysis of the December controls: answer-row interventions, label balance, embedding scale, seeds |
| `src/grokking/batch.py`, `scripts/run_batch.sh` | parallel training of a manifest's runs (one process per run, no shell) |
| `scripts/reproduce_*.sh` | regenerate results: `legacy` (original November runs), `controls` (December runs), `fresh` (runs trained from scratch) |
| `experiments/*.json` | experiment manifests (the legacy batch and the December controls) |
| `results/` | small, tracked JSON results and per-seed metrics with provenance |
| `tests/` | unit and integration tests |

## Limitations

- One architecture and modulus (113), 3 seeds per condition; the full PyTorch-init and random-split weight-decay-0
  comparisons have one seed each. Training budgets are 20,000-40,000 updates; runs that had not generalized by then
  (weight decay 0, the 113-pair no-wraparound sets) might do so later.
- Key frequencies are chosen from final models, so frequency-based measures over training are retrospective.
- Model and data seeds were separated only for the first-slot and a ≤ b splits, with 3 values each.
- No wraparound: at ~3,800 pairs, balanced labels still give the 112 answers, so imbalance is not necessary for them
  under the tested conditions; other influences of the label distribution are not ruled out, and what the model
  computes on wraparound pairs (saturating addition or something else) is still not established. Perfect label
  balance could only be tested at 113 pairs, where nothing generalizes within 20,000 updates.
- The held-out-answer supervision test trains only row c₀ of a frozen network, with one optimizer setting. It shows
  that a few positive examples are sufficient under that procedure, not that they are necessary (the Fourier
  reconstruction needs none) or what full training would learn from a few c₀ examples.
- The embedding-scale sweep varies one factor of the PyTorch initialization; interactions with the others were not
  tested.
- The a ≤ b explanation (position-asymmetric frequency components) is the best fit to the measurements, not an
  established mechanism.

## References

- Power, Burda, Edwards, Babuschkin, Misra (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177
- Nanda, Chan, Lieberum, Smith, Steinhardt (2023). *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR. arXiv:2301.05217
- Liu, Michaud, Tegmark (2022). *Omnigrok: Grokking Beyond Algorithmic Data.* arXiv:2210.01117
- Zhong, Liu, Tegmark, Andreas (2023). *The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks.* NeurIPS. arXiv:2306.17844
- Lyu, Jin, Li, Du, Lee, Hu (2023). *Dichotomy of Early and Late Phase Implicit Biases Can Provably Induce Grokking.* arXiv:2311.18817
- Fang, He, Long, Su (2021). *Exploring Deep Neural Networks via Layer-Peeled Model: Minority Collapse in Imbalanced Training.* PNAS. arXiv:2101.12699
- He et al. (2026). *On the Mechanism and Dynamics of Modular Addition: Fourier Features, Lottery Ticket, and Grokking.* arXiv:2602.16849
- Exoo, Bietti, Sous (2026). *Assign and Add: A Mechanistic Study of Compositional Arithmetic.* arXiv:2605.31497
