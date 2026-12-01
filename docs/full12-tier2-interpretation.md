# Tier2 descriptive observations

Adaptive screening rule met the frozen observed-baseline-dominator criteria.
The input selected for S4 is `run_df66545c05a0fe1c`, with 9 features.
This is a descriptive selection rule with zero margin; it is not a statistical
noninferiority or equivalence test.

- Adaptive selected vs Full12 W0 k=2, inner screening S_R0 silhouette: 0.171985 vs 0.171318.
- Adaptive selected vs Full12 W0 k=2, inner screening S_R1 silhouette: 0.205264 vs 0.186676.
- Adaptive selected vs Full12 W0 k=2, inner screening History eta-squared: 0.207572 vs 0.444849.

Resampling stability is summarized as ARI/NMI to the full-train seed42 partition.
The three confirmation seeds describe initialization variation; they are not a
confidence interval. Raw cluster profiles and per-resample profile dispersion are
available in the Tier2 artifacts. No causal or business-impact interpretation is
derived from these measurements.
