> **注意**：以下旧审计仅针对原版 20K 代码。10K 新实验必须在服务器上重新运行和审核；CPU 验证状态见 `docs/CHANGELOG_10K.md`。

# Validation record (2026-12-11)

| Test | Outcome |
|---|---|
| Both uploaded `.tar.gz` archives readable and safe to extract | PASS; no unsafe paths or symlinks |
| Original V9 and B1–B3 `zo_core.py` equality | PASS; byte-identical SHA256 |
| Frozen Case I 4096-state banks included | PASS; hashes compared with archive manifest |
| B1/B2/B3 analytic PDE, exact Hessian and directional query consistency | PASS, CPU |
| Symmetric stop-gradient ICR gradient identity | PASS, CPU |
| 14-unit-test suite | PASS, CPU |
| B1/B2/B3 two-step EMA checkpoints versus original trainer (seed 2101, d=20) | PASS; exact tensor equality for all parameters |
| B1 two-step CPU pilot end-to-end including post-hoc Hessian evaluation | PASS; explicitly non-paper mode |
| Case I d=20 two-step weight parity versus original V9 on synthetic parameters | PASS; exact tensor equality, not official parameter identity |
| Case I d=100 synthetic-parameter independent-ICR gradient test | PASS, CPU; not a paper result |
| Case I random-feature inputs | Missing from original uploads; pinned fetch + SHA check implemented; external retrieval not exercised here |
| Case I 20k-step CUDA production and all 24 full paper runs | NOT VERIFIED; no GPU in environment |
| B2 100D manuscript joint direction-sign number | NOT VERIFIED; original source has direction-only metric |
| Time-FD strong residual versus paper tables | NOT VERIFIED; both definitions are output distinctly |
| Cross-hardware numerical equivalence | NOT GUARANTEED |

See `docs/MANUSCRIPT_RECONCILIATION_CN.md` for details.

| B1–B3 shipped 4096-state test banks | Newly generated with original generator, SHA256 frozen; not byte-verified against the historical evaluation archives |
