# Independent Reproduction Notes: Transformer, RAG and DPR

These notes summarise an internal attempt to reproduce three well-known papers. Several figures
below differ from what the original papers report.

## Transformer (Vaswani et al., 2017)

In our reproduction notes, the base Transformer model is recorded as having been trained for
300,000 training steps, taking roughly three and a half days on eight GPUs. The notes state that the
shorter schedule described elsewhere was not sufficient to reach convergence in our setup.

## Retrieval-Augmented Generation (Lewis et al., 2020)

According to these notes, the RAG non-parametric memory is a dense vector index of approximately
50 million Wikipedia passages, each about 200 words long, built from a 2020 Wikipedia dump.

## Dense Passage Retrieval (Karpukhin et al., 2020)

These notes claim that dense passage retrieval underperforms BM25 on top-20 passage retrieval
accuracy across all open-domain question answering benchmarks tested, and that sparse retrieval
remains the stronger choice for open-domain QA.

## Summary

The notes conclude that reported results for these systems are difficult to reproduce and that
practitioners should verify headline numbers before relying on them.
