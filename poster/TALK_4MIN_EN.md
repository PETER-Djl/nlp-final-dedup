# 4-Minute Poster Talk (English)

Jiale Ding (丁嘉乐) · 226040224 · CSC5051/CSC6052/MDS5110 NLP, Fall 2026

## 0:00–0:35 — Hook

"Everyone deduplicates their training data. But at small scale—60 million parameters, one billion tokens—does duplication actually matter?

We ran a controlled experiment: same data, same token budget, only the duplicate rate changes."

## 0:35–1:25 — Method

"In the left column, Fig. 1 shows the three conditions: each uses the same one-billion-token budget, but 0%, 25%, or 50% is spent on duplicated tokens. The unique documents are nested prefixes; duplicates are sampled with replacement.

In the right column, the Methodology box and Fig. 3 summarize the pipeline: OpenWebText, 1.1 million documents. Exact deduplication finds zero exact duplicates in this subset, so we inject duplicates ourselves. We train the same 60M GPT—8 layers, 576 dimensions, context 1024—with two seeds, and evaluate on a clean 10-million-token held-out set."

## 1:25–2:45 — Results

"Here is the main result. The results table is in the right column: the mean validation losses are 3.9955, 3.9995, and 4.0086. So 50% duplication costs about 0.013 nats—roughly 0.33%. 25% is within noise.

Fig. 4 shows the training curves. In panel (a), the three lines are almost on top of each other. Panel (b) makes the small effect visible: the 50% condition is consistently a little worse, about 0.005 to 0.02 nats, but the gap is tiny compared with the seed range.

In the left column, Fig. 2 shows the final loss with individual seeds; the error bars overlap. We also checked memorization: the loss on duplicated training documents is not much lower than on held-out data, so the model is not simply memorizing the repeats."

## 2:45–3:25 — Interpretation

"At this scale, duplication is a second-order effect.

Five hundred million unique tokens are already enough for a 60M model; capacity and training budget are the binding constraints.

Also, our duplicates are exact copies, which are easy to fit. Natural near-duplicates—paraphrases, templates, boilerplate—may be more harmful. So this is a lower bound for real-world duplication."

## 3:25–4:00 — Limitations and takeaway

"Limitations: two seeds, a small model, one billion tokens, English web text. We measure loss, not downstream accuracy.

Takeaway: at small scale, deduplication is cheap insurance, but it is not the main lever. Spend the next GPU hour on model or data scale before aggressive dedup.

Thank you—happy to take questions."

## Poster map (final poster)

| Time | What you say | Poster location | Gesture |
|---|---|---|---|
| 0:00–0:35 | Hook; controlled experiment | Top title + left Introduction | Point at title |
| 0:35–1:25 | Three conditions; data, model, seeds, held-out | Left Fig. 1 + right Methodology + Fig. 3 | Fig. 1 for budget; Fig. 3 for pipeline |
| 1:25–2:45 | Losses; curves overlap; difference; seeds; memorization | Right Results table → Fig. 4(a) → Fig. 4(b) → Key result; left Fig. 2 | Table → 4(a) → 4(b) → Key result → Fig. 2 |
| 2:45–3:25 | Second-order effect; 500M unique enough; near-dups may be worse | Right Key result + left Related work + bottom Takeaway | Point at Key result; then bottom |
| 3:25–4:00 | Limitations; cheap insurance, not main lever | Right Limitations & future work → bottom Takeaway | Slow down; look at audience |

## 90-second backup

"Everyone deduplicates their training data, but does it matter at small scale?

We trained the same 60M GPT for one billion tokens on OpenWebText with 0%, 25%, or 50% duplicated documents. Only the duplicate rate changed.

The three training curves overlap almost completely. Final validation loss is 3.9955, 3.9995, and 4.0086. So 50% duplication costs about 0.013 nats—0.33%—and 25% is within noise.

At this scale, duplication is a second-order effect: 500 million unique tokens are enough for a 60M model. Exact duplicates are also easy to fit; natural near-duplicates may be worse.

So deduplication is cheap insurance, but not the main lever. Spend the next GPU hour on model or data scale. Thank you."

## Stage plan and time checkpoints

1. Arrive 5 minutes early; stand to the left of the poster so Fig. 1 and Fig. 2 are visible.
2. 0:00 point at the title; 0:35 point at Fig. 1 and Fig. 3 for the method.
3. 1:25 start results: Results table → Fig. 4(a) → Fig. 4(b) → Key result → Fig. 2.
4. 2:45 interpretation; 3:25 limitations; finish by pointing at the bottom Takeaway.
5. 4:00 say "Thank you—happy to take questions."

Checkpoints: method done by 1:25; results done by 2:45; conclusion starts by 3:25; finish by 4:00. If over time, cut the memorization detail and the MinHash sentence.

## Timing and delivery

- The 4-minute script is about 600 words; practice with a timer.
- If over 4:00, cut the memorization detail and the related-work sentence first.
- Point at Fig. 4 for "curves overlap" and "the difference panel."
- Memorize: **"At 60M / 1B, 50% duplication costs only 0.3% loss; dedup is cheap insurance, not the main lever."**

## Likely Q&A

**Q: Why not MinHash near-duplicates?**
A: MinHash on 1B tokens is expensive for a three-week project; exact duplicates give a clean causal lower bound. Near-duplicates are future work.

**Q: Why only two seeds?**
A: Compute budget. The effect is within seed/evaluation noise, so we report ranges rather than significance claims.

**Q: Why 60M parameters?**
A: It fits a single 24GB GPU and matches the course's small-scale compute budget; 124M is a natural next step.

**Q: Does this mean dedup is useless?**
A: No. It means at this scale it is not the dominant factor. Dedup may matter more at larger scale or with natural near-duplicates.
