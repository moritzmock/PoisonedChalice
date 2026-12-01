# Deployment-safe M4 judge

This subfolder preserves the original batch-ranked ensemble in the parent M4
folder and adds a batch-independent alternative. It never uses the evaluation
batch to calibrate a score.

The public 10,000-row training split is partitioned deterministically:

- 8,000 rows train the temporary M1, M2 and M3 base experts;
- 2,000 disjoint rows produce out-of-sample expert scores, fit three fixed
  empirical-CDF calibrators, and train the logistic judge;
- the fitted calibrators and judge are frozen before the 1,000-row validation
  split is scored; only its 500 visible labels enter metrics.

The saved `deployable_judge.joblib` accepts three scalar score arrays. A sample's
result is independent of every other inference sample, so it supports unknown
future datasets and streaming inference. The experiment also evaluates M1, M2,
M3, every equal-weight pair, the equal-weight triple, and the learned logistic
judge using the same fixed training-fitted calibration.

Submit from the repository root:

```bash
sbatch M4_TriViewEnsemble/deployable_judge/run_full.batch
```

The design uses a held-out training calibration fold rather than five complete
cross-fitted LLM training runs. This keeps the calibration scores genuinely
out-of-sample while making the experiment computationally practical.

## Full cluster run

Slurm job `278909` completed on one A100 in 31:24 with exit code 0. The run used
the pinned StarCoder2-3B revision `733247c55e3f73af49ce8e9c7949bf14af205928`
and dataset revision `65da2b20d2460959d387bb4b54763f4cf0b6c022`.

| Method | Validation ROC-AUC | 95% bootstrap CI |
| --- | ---: | ---: |
| M1 | 0.779800 | [0.739454, 0.819849] |
| M2 | 0.697463 | [0.651730, 0.741794] |
| M3 | 0.700624 | [0.654044, 0.744660] |
| Equal M1 + M2 | 0.780272 | [0.740192, 0.819746] |
| Equal M1 + M3 | 0.783689 | [0.743669, 0.823089] |
| Equal M2 + M3 | 0.729116 | [0.684416, 0.771525] |
| Equal all | 0.783377 | [0.743256, 0.822151] |
| Learned logistic judge | **0.796190** | [0.757275, 0.833982] |

The learned judge improved over M1 by 0.016391 AUROC, but its paired 95%
bootstrap interval was [-0.004226, 0.037015]. Treat that gain as exploratory,
not conclusive. Public validation labels had also been inspected in earlier
experiments. Detailed scores and the frozen artifact are under
`results/job_278909/evaluation/`.
