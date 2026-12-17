# Does Document Duplication Matter at Small Scale?
## A Controlled GPT Pretraining Study at a Fixed Token Budget

**Jiale Ding** · Student ID 226040224
CSC5051 / CSC6052 / MDS5110 NLP, Fall 2026, CUHK-Shenzhen

> Draft for the course Overleaf template. Figure placeholders refer to
> `poster/figures/`; replace them with the template's figure environments.

---

## Abstract

Data deduplication is a standard step in large language model (LLM) pretraining, but its benefit is usually measured at large scale. We study document-level duplication in a controlled small-scale setting: a 60M-parameter GPT-2-style model trained for 1B tokens on OpenWebText, with 0%, 25%, or 50% of the token budget spent on duplicated documents. The unique documents are nested prefixes, so only the duplicate rate changes. Across two seeds, final validation loss is **3.9955** (0%), **3.9995** (25%), and **4.0086** (50%). The 50% condition is 0.0132 nats (0.33%) worse, while the 25% difference is within seed and evaluation noise. Training curves overlap almost completely, and we find no strong memorization of duplicated training documents. At this scale, duplication is a second-order effect: 500M unique tokens are sufficient for a 60M model, and capacity/training budget are the binding constraints. We release code, configurations, and a data card.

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
2. A clean **small-effect/null result**: 50% duplication costs about 0.013 nats (0.33%) validation loss, and 25% is within noise.
3. A cost analysis (about 24 GPU-hours on one RTX 4090D, roughly ¥45) and an open code/data pipeline.

We do **not** claim that deduplication is useless. We claim that, at this scale, it is not the dominant factor; scale and data diversity matter more.

---

## 2. Related Work

**Deduplication.** Lee et al. (2021) study exact and near-duplicate removal in C4 and show improved language modeling and reduced verbatim memorization. Hernandez et al. (2022) analyze repeated data and show that duplication can distort scaling behavior. Our work is a scaled-down, controlled replication of the qualitative deduplication finding, with an explicit duplicate-rate axis.

**Data quality and filtering.** FineWeb and FineWeb-Edu (Penedo et al., 2024) show that quality filtering and curation can substantially change downstream performance at scale. We study a simpler intervention—document-level exact duplication—and hold the token budget fixed, so the comparison isolates repetition rather than general data quality.

**Small GPT training.** We use a GPT-2-style decoder (Radford et al., 2019) and the nanoGPT training recipe (Karpathy, 2022). The 60M scale is chosen to fit a single 24GB GPU and to make six training runs feasible within a course project.

**Token budgets.** Chinchilla (Hoffmann et al., 2022) highlights the importance of matching model size and token budget. Our 60M model sees 1B tokens (about 16 tokens per parameter), which is in the same order as compute-optimal budgets; the experiment therefore tests duplication under a reasonable, not artificially small, token budget.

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

As a secondary probe, we also evaluate on:

- `val_dup050`: a 10M-token validation set with 50% duplicated documents, to test whether the ranking changes when the evaluation distribution itself contains duplicates;
- `train_dup050`: random windows from the duplicated training data, to check for strong memorization.

---

## 4. Evaluation Protocol

The main metric is held-out cross-entropy loss (nats per token). Lower is better. We report the mean of two seeds and the full seed range rather than a single number. Because two seeds are insufficient for a meaningful significance test, we treat differences smaller than the seed range as inconclusive.

The comparison is fair by construction: model architecture, tokenizer, optimizer, learning-rate schedule, total tokens, batch size, and hardware are identical. The only manipulated variable is the duplicate rate. The unique documents are nested, so the 25% and 50% conditions do not see different source documents—they see fewer unique documents and more repetitions of the same prefix.

---

## 5. Results

### 5.1 Main result

**Table 2. Final validation loss (50-batch evaluation).**

| Condition | Seed 1337 | Seed 42 | Mean | Seed range | Δ vs 0% |
|---|---:|---:|---:|---:|---:|
| 0% duplicate | 4.0055 | 3.9855 | **3.9955** | 3.9855–4.0055 | — |
| 25% duplicate | 3.9953 | 4.0036 | **3.9995** | 3.9953–4.0036 | +0.0040 (0.10%) |
| 50% duplicate | 3.9969 | 4.0204 | **4.0086** | 3.9969–4.0204 | **+0.0132 (0.33%)** |

The 50% condition is about 0.0132 nats worse than the 0% condition, a relative increase of 0.33%. The 25% condition is 0.0040 nats worse, which is well within the seed range. The seed ranges of the three conditions overlap substantially: the 0% range spans 0.0200 nats, larger than the 0.0132 difference between the 0% and 50% means.

### 5.2 Training curves

Figure 1 shows validation loss during training. The three curves are almost indistinguishable: at every evaluation point, the differences are small compared with the vertical scale of the plot. The difference panel makes the small effect visible: the 50% condition is consistently slightly worse (roughly +0.005 to +0.02 nats) after the early part of training, while the 25% condition fluctuates around zero. The effect is real in direction but small in magnitude.

**[Figure 1 here: `main_figure.png`. Caption: (a) Validation loss during training; (b) difference from the 0%-duplicate baseline. Curves overlap almost completely; the 50% condition is consistently slightly worse.]**

### 5.3 Memorization probe

Table 3 compares loss on duplicated training windows (`train_dup050`) with clean held-out loss. The 50% model does not show a large train–val gap: its duplicated-window loss is 3.9914 and 4.0164, versus held-out 3.9969 and 4.0204. The 0% model's duplicated-window loss is 4.0219 and 4.0030, versus held-out 4.0055 and 3.9855. The differences are small and not consistently in the memorization direction. This probe is confounded by distribution differences between the duplicated prefix and the held-out set, so we treat it as suggestive rather than definitive.

**Table 3. Train-window vs held-out loss (50-batch evaluation).**

| Run | `train_dup050` loss | `val.bin` loss |
|---|---:|---:|
| `dup000` / seed 1337 | 4.0219 | 4.0055 |
| `dup000` / seed 42 | 4.0030 | 3.9855 |
| `dup025` / seed 1337 | 4.0067 | 3.9953 |
| `dup025` / seed 42 | 4.0159 | 4.0036 |
| `dup050` / seed 1337 | 3.9914 | 3.9969 |
| `dup050` / seed 42 | 4.0164 | 4.0204 |

### 5.4 Interpretation

At 60M parameters and 1B tokens, document duplication is a **second-order effect**. The 50% condition still has 500M unique tokens, which appears sufficient for a model of this size; the model is more likely limited by capacity and training budget than by the repetition itself. The 25% condition is indistinguishable from the baseline within noise.

There are two plausible reasons the effect is smaller than one might expect from large-scale deduplication studies. First, exact duplicates are easy to fit and may not distort the learned distribution as much as natural near-duplicates (paraphrases, templates, boilerplate). Second, at this scale the model is far from saturation; additional unique data may not be the binding constraint.

---

## 6. Failures and Limitations

**The effect is small and within noise.** With two seeds, the 0.0132-nat difference between 0% and 50% is smaller than the seed range (0.0200 nats). We therefore cannot claim a statistically significant penalty. The honest conclusion is a small, consistent direction with substantial uncertainty.

**Synthetic exact duplicates.** We inject exact copies rather than sampling natural near-duplicates. This gives a clean causal estimate but may underestimate the harm of real-world duplication. MinHash near-duplicate conditions are future work.

**Scale.** The model is 60M parameters and the budget is 1B tokens. The conclusion may not transfer to 1B+ models or 100B+ tokens, where data repetition can interact with scaling laws.

**Two seeds.** We report ranges rather than confidence intervals. More seeds would tighten the estimate but would multiply the compute cost.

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
