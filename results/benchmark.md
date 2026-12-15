Corpus: 81 passages. Queries: 118 (44 keyword, 74 paraphrase).

### All queries (118 queries)

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.712 | 0.792 | 0.869 | 0.779 | 0.810 |
| LSA (dense) | 0.703 | 0.801 | 0.852 | 0.773 | 0.806 |
| Char n-gram (dense) | 0.712 | 0.797 | 0.869 | 0.779 | 0.807 |
| Hybrid: BM25 + LSA | 0.712 | 0.792 | 0.860 | 0.778 | 0.810 |
| Hybrid: BM25 + char n-gram | 0.695 | 0.835 | 0.890 | 0.782 | 0.818 |
| Hybrid: all three | 0.720 | 0.826 | 0.886 | 0.791 | 0.822 |

### Keyword queries (44 queries)

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| LSA (dense) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Char n-gram (dense) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid: BM25 + LSA | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid: BM25 + char n-gram | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid: all three | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Paraphrase queries (74 queries)

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.541 | 0.669 | 0.791 | 0.648 | 0.697 |
| LSA (dense) | 0.527 | 0.682 | 0.764 | 0.638 | 0.690 |
| Char n-gram (dense) | 0.541 | 0.676 | 0.791 | 0.647 | 0.692 |
| Hybrid: BM25 + LSA | 0.541 | 0.669 | 0.777 | 0.646 | 0.696 |
| Hybrid: BM25 + char n-gram | 0.514 | 0.736 | 0.824 | 0.652 | 0.709 |
| Hybrid: all three | 0.554 | 0.723 | 0.818 | 0.667 | 0.715 |

### Is any of them really better than BM25?

Difference in nDCG@10 on the paraphrase queries, with a 95% paired bootstrap interval.

| Retriever | Difference from BM25 | 95% interval | Verdict |
|---|---|---|---|
| LSA (dense) | -0.007 | -0.032 to +0.017 | no clear difference |
| Char n-gram (dense) | -0.005 | -0.073 to +0.062 | no clear difference |
| Hybrid: BM25 + LSA | -0.001 | -0.012 to +0.011 | no clear difference |
| Hybrid: BM25 + char n-gram | +0.012 | -0.031 to +0.050 | no clear difference |
| Hybrid: all three | +0.018 | -0.012 to +0.046 | no clear difference |

### Paraphrase queries that every retriever got wrong at rank 1: 26 of 74

| Query | Wanted | BM25 returned |
|---|---|---|
| laser scanner that is fooled by windows but fine at night | sens-lidar | est-amcl |
| getting range from a pair of side-by-side cameras | sens-stereo | est-vo |
| robot believes it drove further than it did on gravel | sens-encoder, mob-slip | safe-ssm |
| cheap rangefinder that can see clear plastic | sens-ultrasonic | sens-encoder |
| keeping several possible locations alive at the same time | est-particle | safe-ssm |
| drawing a floor plan while working out where you are in it | est-slam | sens-depthcam |
| robot realises it has been here before and straightens its map | est-loop | est-slam |
| working out how far you moved from video alone | est-vo | sens-depthcam |
