# Shape inference
Rank constraints are applied with `WithRank`; `Merge` validates B, S, and H across inputs while
preserving unknown dimensions. Python graph-construction tests execute this code without kernels.
