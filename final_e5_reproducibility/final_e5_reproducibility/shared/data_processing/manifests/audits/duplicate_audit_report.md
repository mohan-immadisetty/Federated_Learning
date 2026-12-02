# Duplicate and leakage audit

## Existing controls (verified, unchanged)

**Split builder** (`splits\combined_rice_datasets\split_meta.json`):
- 1,349 exact md5 duplicates removed.
- Near-duplicate families (256-bit dihedral dHash ≤ 8 and thumbnail MAE ≤ 3) kept within one split, including 351 cross-source families.
- 79 label-conflicting duplicates excluded.

**Re-audit of 2026-10-14** (64-bit dHash ≤ 4 and MAE ≤ 3):
- 444 val/test images with a near-copy in another partition, excluded from all evaluation.
- Of these, 190 are validation and 254 are test.

**Re-checked now:** zero md5 hashes or duplicate families cross splits.

## New embedding-based check (label-free, DINOv2-base cosine to the nearest training image)

| Split | Threshold | Images with a training neighbour | Already excluded | New | New and cross-client |
|---|---:|---:|---:|---:|---:|
| val | 0.95 | 1,919 | 173 | 1,746 | 82 |
| val | 0.97 | 1,374 | 163 | 1,211 | 50 |
| val | 0.985 | 458 | 115 | **343** | 8 |
| test | 0.95 | 1,899 | 231 | 1,668 | 66 |
| test | 0.97 | 1,351 | 217 | 1,134 | 26 |
| test | 0.985 | 461 | 152 | **309** | 1 |

**What the new matches are:**
- Of the 343 new validation matches at 0.985, 287 are paddy_doctor, 23 sethy, 22 bd_rice8, 9 philippines and 2 riceleafbd. 97% have the same class as their training neighbour.
- Visual inspection (`stage1_audit\val_train_embedding_neardup_examples.png`) shows **consecutive shots of the same plant or leaf from the same session**, not byte or crop duplicates. Hash methods cannot detect them.

**Interpretation:** this is **session-level leakage**. It makes the official validation (and test) numbers somewhat optimistic, mainly for paddy_doctor, where accuracy is about 96% anyway.

**Rules followed:** the official validation and test sets were **not** changed (no removal of evaluation images). Instead every result is reported on:
1. the official filtered validation set (n = 2,854);
2. a **strict subset**: validation images with DINOv2 cosine < 0.985 to every training image (n = 2,511);
3. **family-weighted** metrics, where each duplicate family counts once (2,195 families; sethy's 590 validation images are 56 families).

**Ranking is unaffected:**
- The best method stays best on all three views: 92.61% official, 92.00% strict, 94.00% family-weighted accuracy.
- The gap to the original model is the same size on the strict subset (+8.2 points accuracy).

**Recommendations:**
- **Report the strict and family-weighted views in any paper.**
- **A future split rebuild should group by session/plant** (embedding clusters, cosine ≥ 0.985) as well as by hash family. That needs your approval and would change all historical numbers.
- Test images are listed in `stage1_audit\embedding_near_duplicates_test_vs_train.csv` (no labels used) for the final report's sensitivity analysis.
