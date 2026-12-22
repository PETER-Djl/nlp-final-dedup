# Does Document Duplication Matter at Small Scale?
## A Controlled GPT Pretraining Study at a Fixed Token Budget

**Jiale Ding** · Student ID 226040224
CSC5051 / CSC6052 / MDS5110 NLP, Fall 2026, CUHK-Shenzhen

> Draft for the course Overleaf template. Figure files are in `report/` and
> `poster/figures/`; the Overleaf bundle is `report_overleaf.zip`.

---

## Abstract

Data deduplication is standard in large language model (LLM) pretraining, but its benefit is usually measured at large scale. We study document-level duplication in a controlled small-scale setting: a 60M-parameter GPT-2-style model trained for 1B tokens on OpenWebText, with 0%, 25%, or 50% of the token budget spent on duplicated documents. The unique documents are nested prefixes, so only the duplicate rate changes. Across two seeds, final validation loss is **3.9955** (0%), **3.9995** (25%), and **4.0086** (50%); the 50% condition is 0.0132 nats (0.33%) worse. However, a paired-seed analysis shows that the ordering reverses across seeds (50% minus 0%: −0.0086 for seed 1337 and +0.0349 for seed 42), and a descriptive 95% confidence interval is [−0.055, +0.081]; with only two seeds the clean-validation penalty is not statistically established. In contrast, training loss falls with duplicate rate while clean validation loss rises, so the validation-minus-training gap grows monotonically from **+0.001** (0%) to **+0.013** (25%) to **+0.032** (50%). A dedicated duplicated-training-window probe shows the same ordering (+0.017, +0.012, −0.005 relative to clean validation). Duplicating the validation set hurts all models by roughly 0.02 nats and gives the 50% model no relative advantage. At this scale, duplication is a second-order effect on clean held-out loss, but it makes repeated training data measurably easier to fit, consistent with mild overfitting/memorization; model capacity and training budget remain the main constraints.

---

## 1. Introduction

Deduplicating pretraining data is widely treated as a default best practice. Lee et al. (2021) show that removing duplicates improves language modeling and reduces memorization, and subsequent industrial data pipelines routinely apply deduplication before training. Most of this evidence, however, comes from large models and large token budgets. Small-scale projects—course projects, single-GPU experiments, rapid prototypes—face a different question: **at a fixed 1B-token budget and a 60M-parameter model, is deduplication the best place to spend effort?**

We isolate this question with a controlled experiment. Starting from an exact-deduplicated OpenWebText subset, we construct three training sets of exactly 1B tokens each:

- **0% duplicate:** 1.0B unique tokens.
- **25% duplicate:** 0.75B unique tokens + 0.25B duplicated tokens.
- **50% duplicate:** 0.5B unique tokens + 0.5B duplicated tokens.

The unique documents are nested prefixes, and duplicates are sampled with replacement from the same prefix. The model, tokenizer, optimizer, learning-rate schedule, total token budget, and hardware are identical across conditions; only the duplicate rate changes. We train two seeds per condition and evaluate on a fixed 10M-token held-out set.

Our contributions are:

1. A controlled dose–response study of document-level duplication at a small, reproducible scale.
2. A clean held-out result with an explicit uncertainty analysis: the 50% condition is 0.0132 nats (0.33%) worse in the mean, but paired seed differences reverse sign and a power calculation implies that about 22 seeds per condition would be needed to detect this effect at 80% power.
3. A generalization analysis: duplicated data lowers training loss while raising clean validation loss, the validation–training gap grows monotonically with duplicate rate, and training on duplicates does not help on a duplicated validation set.
4. A cost analysis (about 24 GPU-hours on one RTX 4090D, roughly ¥45) and an open code/data pipeline.

We do **not** claim that deduplication is useless. We claim that, at this scale, its effect on clean held-out loss is small and uncertain, while its effect on how the model fits repeated data is detectable; scale and data diversity matter more.

---

## 2. Related Work

**Deduplication.** Lee et al. (2021) study exact and near-duplicate removal in C4 and show improved language modeling and reduced verbatim memorization. Hernandez et al. (2022) analyze repeated data and show that duplication can distort scaling behavior. Our work is a scaled-down, controlled replication of the qualitative deduplication finding, with an explicit duplicate-rate axis and paired-seed uncertainty analysis.

**Data quality and filtering.** FineWeb and FineWeb-Edu (Penedo et al., 2024) show that quality filtering and curation can substantially change downstream performance at scale. We study a simpler intervention—document-level exact duplication—and hold the token budget fixed, so the comparison isolates repetition rather than general data quality.

**Small GPT training.** We use a GPT-2-style decoder (Radford et al., 2019) and the nanoGPT training recipe (Karpathy, 2022). The 60M scale is chosen to fit a single 24GB GPU and to make six training runs feasible within a course project.

**Token budgets.** Chinchilla (Hoffmann et al., 2022) highlights the importance of matching model size and token budget. Our 60M model sees 1B tokens (about 16 tokens per parameter), which is in the same order as compute-optimal budgets; the experiment therefore tests duplication under a reasonable, not artificially small, token budget.

**Overfitting and evaluation sensitivity.** Repeated data can be memorized even when held-out loss changes little. We therefore add two complementary probes: a training–validation gap and evaluation on duplicated held-out data. Unlike a single correlation between duplicate rate and held-out loss, these probes ask whether duplication changes how the model fits data it has already seen.

---

## 3. Method

### 3.1 Data

We use the OpenWebText training split (`Skylion007/openwebtext`). We stream the dataset, normalize whitespace, filter documents shorter than 100 characters or longer than 200,000 characters, and apply **exact document-level deduplication** using a BLAKE2b-128 hash of the normalized text. The resulting subset contains:

- 1,116,255 documents;
- 1,210,001,791 GPT-2 tokens;
- 10,000,000 held-out validation tokens;
- **0 exact duplicates** in this subset (0.00%);
- 4.548 bytes per token on average.

Near-duplicates (paraphrases, templates, boilerplate) were not removed; this is a limitation. Because exact duplicates are essentially absent in the natural subset, we inject duplicates ourselves to obtain a controlled dose–response.

### 3.2 Conditions

Table 1 summarizes the three conditions. All conditions contain exactly 1B tokens. The unique documents are **nested prefixes** of the same shuffled training pool: the 50% condition uses the first 500M unique tokens, the 25% condition the first 750M, and the 0% condition the first 1B. Duplicated tokens are sampled with replacement from the same unique prefix. Thus the conditions differ only in how much of the fixed token budget is spent on repeated documents, not in the source distribution.

The average unique document is about 1,084 GPT-2 tokens. The 25% condition drew 229,857 duplicate document samples and the 50% condition 460,519; in token terms, the 25% condition repeats one third of a copy of its unique prefix, whereas the 50% condition adds about one full extra copy.

**Table 1. Training conditions.**

| Condition | Unique tokens | Duplicated tokens | Total tokens | Unique documents |
|---|---:|---:|---:|---:|
| `dup000` | 1,000,000,000 | 0 | 1,000,000,000 | 922,411 |
| `dup025` | 750,000,000 | 250,000,000 | 1,000,000,000 | 691,765 |
| `dup050` | 500,000,000 | 500,000,000 | 1,000,000,000 | 461,010 |

### 3.3 Model

We train a 60M-parameter GPT-2-style decoder from scratch:

- 8 transformer layers, 8 attention heads, 576 hidden dimensions;
- context length 1024;
- GPT-2 BPE tokenizer, vocabulary padded to 50,304;
- tied input/output embeddings;
- dropout 0.0, no linear biases.

### 3.4 Training

All runs use the same recipe:

- 1B training tokens (about 1,907 optimizer steps);
- batch size 0.5M tokens per step (16 micro-batches × 32 gradient-accumulation steps × 1024 tokens);
- AdamW with β = (0.9, 0.95), weight decay 0.1;
- learning rate 6e-4, warmup 20M tokens, cosine decay to 6e-5;
- gradient clipping 1.0;
- bf16 mixed precision;
- two seeds: 1337 and 42;
- one NVIDIA RTX 4090D (24GB).

The six runs took about **24 GPU-hours** in total, at roughly **¥45** of rental cost.

### 3.5 Evaluation

We evaluate on a fixed **10M-token held-out set** that is disjoint from all training documents. For each checkpoint we sample 50 batches of 16 × 1024 tokens with a fixed random seed and report cross-entropy loss, perplexity, and bits per token. The final numbers in Table 2 use the 50-batch evaluation; the training curves use 20-batch evaluations every 50M tokens, which are slightly noisier.

As secondary probes, we evaluate on:

- `val_dup050`: a 10M-token validation set with 50% duplicated documents, to test whether the ranking changes when the evaluation distribution itself contains duplicates;
- `train_dup050`: random windows from the first 500M unique tokens (a set seen by all conditions), to test whether repeated training documents are fit better.

We also record the training loss during training. For the gap analysis we use the mean of the last 20 logged training-loss values (a smoother estimate than a single noisy step) and compare it with the final 50-batch validation loss.

---

## 4. Evaluation Protocol

The main metric is held-out cross-entropy loss (nats per token). Lower is better.

**Paired seeds and uncertainty.** Seeds are paired across conditions: seed 1337 and seed 42 are used for every condition. We report per-seed values, the condition mean and sample standard deviation (SD), the paired difference for each seed (condition minus 0%), and a descriptive Welch 95% confidence interval for the mean difference. With only two seeds per condition the intervals are wide and the usual t-test assumptions are weak, so we use them descriptively rather than as a significance test.

**Power.** Using the observed pooled seed SD, a post-hoc two-sided calculation at α = 0.05 and 80% power suggests that about 22 seeds per condition would be needed to detect the observed 0.0132-nat difference between 50% and 0%, and about 116 seeds per condition for the 0.0040-nat difference between 25% and 0%. These are rough estimates (the SD itself is estimated from two seeds), but they show that the six-run experiment is underpowered for effects of this size.

**Generalization gap.** We define the gap as clean validation loss minus last-step training loss. A positive gap means the model fits its training batches better than clean held-out data. Because each condition trains on its own duplicated distribution, a lower training loss for the 50% condition is expected in part from repetition; the gap is therefore interpreted together with the fixed duplicated-training-window probe and the duplicated-validation probe.

**Fairness.** Model architecture, tokenizer, optimizer, learning-rate schedule, total tokens, batch size, and hardware are identical. The only manipulated variable is the duplicate rate. The unique documents are nested, so the 25% and 50% conditions do not see different source documents—they see fewer unique documents and more repetitions of the same prefix.

---

## 5. Results

### 5.1 Final validation loss and seed uncertainty

**Table 2. Final validation loss (50-batch evaluation), seed uncertainty, and paired differences.**

| Condition | Seed 1337 | Seed 42 | Mean | SD | Paired Δ vs 0% (1337 / 42) | Descriptive 95% CI of mean Δ |
|---|---:|---:|---:|---:|---:|---:|
| 0% duplicate | 4.0055 | 3.9855 | **3.9955** | 0.0142 | — | — |
| 25% duplicate | 3.9953 | 4.0036 | **3.9995** | 0.0058 | −0.0102 / +0.0181 | [−0.074, +0.082] |
| 50% duplicate | 3.9969 | 4.0204 | **4.0086** | 0.0166 | −0.0086 / +0.0349 | [−0.055, +0.081] |

The mean 50% condition is about 0.0132 nats (0.33%) worse than 0%, and the 25% condition is 0.0040 nats (0.10%) worse. But the paired differences change sign across seeds: on seed 1337 the 50% condition is 0.0086 nats *better* than 0%, while on seed 42 it is 0.0349 nats worse; the 25% condition likewise moves from −0.0102 to +0.0181. The 0% seed range itself is 0.0200 nats, larger than the 0.0132 mean difference. The descriptive confidence intervals are wide and include zero. We therefore cannot claim a statistically established clean-validation penalty; the honest summary is a small positive mean with substantial seed uncertainty.

### 5.2 Training dynamics

Figure 1 shows validation loss during training. The three curves are almost indistinguishable at the plot scale. The difference panel makes the small effect visible: the 50% condition is slightly worse after roughly 0.2B tokens, while the 25% condition fluctuates around zero. At the selected milestones the 50% minus 0% gap is +0.009 at 0.2B, +0.008 at 0.4B, +0.007 at 0.6B, +0.010 at 0.8B, and +0.0132 at the final 1B evaluation; the 25% gap is −0.008, +0.001, +0.001, and +0.003 at the same milestones. Across the training-time evaluations, the seed-averaged curve differs from 0% by a mean of **+0.010 nats** for 50% and **−0.003 nats** for 25%. The 50% penalty is therefore tiny and stable, not a large degradation that emerges late in training.

**[Figure 1 here: `main_figure.png`. Caption: (a) Validation loss during training; (b) difference from the 0%-duplicate baseline. Curves overlap almost completely; the 50% condition is consistently slightly worse.]**

### 5.3 Generalization gap and evaluation-set sensitivity

Figure 2(a) makes the paired-seed issue visual: the condition ordering reverses between seeds. Figure 2(b) shows a more robust pattern: although clean validation loss changes little, the gap between clean validation loss and last-step training loss grows monotonically with duplicate rate.

**Table 3. Evaluation-set sensitivity and the training–validation gap (seed means; 50-batch evaluation).**

| Condition | Clean val (`val.bin`) | 50%-dup val (`val_dup050`) | Δ dup − clean | Train window (`train_dup050`) | Δ train-window − clean | Val − last train |
|---|---:|---:|---:|---:|---:|---:|
| 0% duplicate | 3.9955 | 4.0157 | +0.0202 | 4.0124 | +0.0169 | **+0.0012** |
| 25% duplicate | 3.9995 | 4.0177 | +0.0182 | 4.0113 | +0.0118 | **+0.0134** |
| 50% duplicate | 4.0086 | 4.0294 | +0.0208 | 4.0039 | −0.0047 | **+0.0323** |

Three observations stand out. First, the training loss falls with duplicate rate—mean last-20-step training losses are 3.9943 (0%), 3.9860 (25%), and 3.9764 (50%)—while clean validation loss rises. The validation-minus-training gap is +0.001, +0.013, and +0.032 nats, respectively. Both 50% seeds have a positive gap (+0.0313 and +0.0333), while the 0% seeds straddle zero (+0.0074 and −0.0050); the ordering is consistent with mild overfitting to repeated data. Second, the dedicated duplicated-training-window probe shows the same direction: relative to clean validation, the 0% and 25% models are worse on the fixed training windows (+0.0169 and +0.0118) while the 50% model is slightly better (−0.0047). Third, duplicating the validation set hurts all three models by roughly 0.018–0.021 nats, and the 50% model gains no relative advantage on that duplicated validation set (Δ +0.0208 versus +0.0202 for 0%). In other words, training on duplicates does not make the model better at handling unseen duplicated text; it mainly makes the seen repeated training data easier to fit.

**[Figure 2 here: `fig_seed_gap.png`. Caption: (a) Final validation loss for each seed; the condition ranking reverses between seeds. (b) Generalization gap (clean validation loss − last-step training loss); bars are seed means and black dots are individual seeds. The gap grows monotonically with duplicate rate.]**

### 5.4 Interpretation

At 60M parameters and 1B tokens, document duplication is a **second-order effect for clean held-out loss**: the 50% condition still has 500M unique tokens, which appears sufficient for a model of this size, and the clean-validation difference is small and not statistically established with two seeds. The larger and more consistent signal is in how the model fits its own training data: duplicated data lowers training loss and opens a validation–training gap, without improving performance on duplicated validation text.

There are two plausible reasons the clean held-out effect is smaller than one might expect from large-scale deduplication studies. First, exact duplicates are easy to fit and may not distort the learned distribution as much as natural near-duplicates (paraphrases, templates, boilerplate). Second, at this scale the model is far from saturation; additional unique data may not be the binding constraint. As a rough practical translation, on the 0% curve between 0.8B and 1.0B the marginal slope is about 0.15 nats per billion tokens, so 0.0132 nats corresponds to roughly 90M training tokens (about 9% of the budget) in the 0% trajectory—small, but not negligible, and still uncertain.

---

## 6. Failures and Limitations

**The clean-validation effect is small and not statistically established.** With two seeds, the 0.0132-nat difference between 0% and 50% is smaller than the 0% seed range (0.0200 nats), the paired differences reverse sign across seeds, and the descriptive 95% CI is [−0.055, +0.081]. We therefore cannot claim a statistically significant penalty.

**Power.** A rough post-hoc calculation with the observed seed SD suggests about 22 seeds per condition for 80% power to detect 0.0132 nats (50% vs 0%) and about 116 seeds for 0.0040 nats (25% vs 0%). Six runs are far below this requirement; the study is descriptive, not a confirmatory test.

**Synthetic exact duplicates.** We inject exact copies rather than sampling natural near-duplicates. This gives a clean causal estimate but may underestimate the harm of real-world duplication. MinHash near-duplicate conditions are future work.

**The memorization probes are indirect.** The training–validation gap is computed on each condition's own training distribution, and the duplicated-training-window probe is a fixed subset of documents rather than a matched held-out set. Both point in the same direction, but neither is a generation-level extraction test (e.g., measuring verbatim continuation of prompts). A direct memorization benchmark is future work.

**Scale.** The model is 60M parameters and the budget is 1B tokens. The conclusion may not transfer to 1B+ models or 100B+ tokens, where data repetition can interact with scaling laws.

**English web text.** OpenWebText is English; the result may not generalize to Chinese or domain-specific corpora.

**Loss only.** We measure held-out loss, not downstream task accuracy. A small loss difference could still matter for downstream performance, or could be irrelevant.

**Evaluation noise.** The 20-batch training-time evaluations and the 50-batch final evaluations differ by up to about 0.015 nats for the same checkpoint, comparable to the effect size. We use the 50-batch numbers for the final table and flag the training curves as slightly noisier.

**What would change our conclusion?** A larger model, a longer token budget, natural near-duplicates, or downstream evaluations could all produce a larger duplication penalty. Our result should be read as a lower bound for this scale and data type, not as evidence that deduplication is unnecessary in general.

---

## 7. Contributions and AI Usage

**Contributions.** This is a single-person project. I designed the experiment, built the data and training pipeline, ran the six training runs, performed the evaluation and analysis, and wrote the report and poster. The code, configurations, data card, and evaluation metrics are available at https://github.com/PETER-Djl/nlp-final-dedup.

**Generative AI usage.** I used generative AI (OpenCode / DeepSeek) to assist with code scaffolding, data-pipeline implementation, debugging, plotting scripts, and language editing. I reviewed and modified the generated code, ran all experiments myself, and verified the reported numbers against the logs and evaluation outputs. The experimental design, result interpretation, and final claims are my responsibility. AI assistance is disclosed here in accordance with the course policy.

---

## References

1. Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2021). *Deduplicating Training Data Makes Language Models Better.* arXiv:2107.06499.
2. Hernandez, D., Kaplan, J., Henighan, T., & McCandlish, S. (2022). *Scaling Laws and Interpretability of Learning from Repeated Data.* arXiv:2205.10487.
3. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners.* OpenAI.
4. Karpathy, A. (2022). *nanoGPT.* https://github.com/karpathy/nanoGPT.
5. Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.* arXiv:2406.17557.
6. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., et al. (2022). *Training Compute-Optimal Large Language Models.* arXiv:2203.15556.
7. Gokaslan, A., & Cohen, V. (2019). *OpenWebText Corpus.* https://skylion007.github.io/OpenWebTextCorpus/.
