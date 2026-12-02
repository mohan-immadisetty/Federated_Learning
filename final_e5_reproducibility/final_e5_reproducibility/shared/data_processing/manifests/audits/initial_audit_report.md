# Initial audit report: data quality and model diagnosis (Stage 1)

Generated 2026-10-21 by `D:\rice\tools\research_stage1_audit.py`; details are in `stage1_audit\`.

**Test-set handling:** no test labels were used. Test images entered only the label-free near-duplicate check.

## 1. Data and split integrity (verified)

**Hashes:**
- Manifest `65bf37f2…`, unchanged.
- Mapping `da892aa2…`, unchanged.
- All hashes are in `stage1_audit\stage1_summary.json`.

**Splits:**
- train 14,212
- val 3,044, of which 2,854 remain after the 190 re-audit exclusions
- test 3,047
- 1,428 images were excluded at build time: 1,349 exact duplicates and 79 label-conflict duplicates

**Duplicate families:** none cross train/val/test, and no md5 appears in two splits.

**The 19 classes and their client coverage** (from `class_client_distribution.csv`):

| Class | Train | Independent families | Clients | Val (filtered) |
|---|---:|---:|---:|---:|
| blast | 2239 | 1527 | 4 | 471 |
| brown_spot | 2109 | 1287 | 5 | 421 |
| tungro | 2083 | 1301 | 4 | 347 |
| bacterial_leaf_blight | 1796 | **873** | 5 | 369 |
| healthy | 1694 | 1625 | 4 | 360 |
| hispa | 1266 | 1259 | 2 | 256 |
| dead_heart | 1000 | 1000 | 1 | 208 |
| downy_mildew | 432 | 430 | 1 | 90 |
| bacterial_leaf_streak | 336 | 335 | 2 | 68 |
| sheath_blight | 268 | 266 | 2 | 56 |
| bacterial_panicle_blight | 234 | 234 | 1 | 51 |
| narrow_brown_spot | 185 | 162 | 2 | 37 |
| leaf_scald | 161 | 159 | 1 | 34 |
| bakanae / grassy_stunt / ragged_stunt / stem_rot | 70 each | 70 each | 1 | 15 each |
| false_smut | 69 | 62 | 1 | 15 |
| sheath_rot | 60 | **49** | 1 | 11 |

- **10 of 19 classes exist on a single client.**
- **Six classes have at most 70 training images**, all from philippines.
- **sethy is extremely redundant:** 3,354 training images in 320 families, and 590 validation images in only **56** families.

## 2. Label consistency (A1): `label_conflict_audit.csv`

Every image is screened with the **label-independent** DINOv2-base embedding (self-supervised, never trained on these labels), using training images only:

| Flag | n | Confidence | Action |
|---|---:|---|---|
| Build-time exact / near-duplicate with conflicting labels | 79 | high | Already excluded by the split builder (kept excluded) |
| Near-identical training image from another family with a different label (cos ≥ 0.97) | 140 | medium | Manual review |
| 8 or more of the 10 nearest other-family neighbours share one different label | 322 | low | Manual review; **not relabelled** |

**Confirmed issue: philippines `sheath_rot` vs sethy `Bacterialblight`.**
- 26 of the 60 sheath_rot training images have a sethy BLB image at DINOv2 cosine 0.908–0.992. The next highest is 0.751.
- **0 of 417** images in the other philippines-only classes reach 0.90 to *any* sethy image.
- Three pairs inspected visually are **the same photographs** (`stage1_audit\sheath_rot_vs_sethy_blb_pairs.png`).
- The two labels cannot both be right for one photo. Which one is right cannot be decided from the data, so no label was changed.

**philippines is a compilation dataset.**
- Its `x__` files (BLB, brown spot, blast, healthy) and parts of `r__` duplicate sethy and paddy_doctor images.
- For example, 113 philippines blast training images share families with sethy.
- Its `r__` files show stretched-border augmentation artefacts.

**sethy BLB vs ragged_stunt_virus.**
- This is the largest single error in the best model: 38 validation images.
- It is **not** a duplicate conflict (no image pair reaches 0.90 between the classes).
- The 38 errors are **2 duplicate families** (about 2–3 leaves, each shipped as roughly 6 augmented crops). Their zoomed wavy leaf margins look like ragged-stunt leaf edges (`stage1_audit\sethy_blb_vs_ragged_stunt.png`).
- Recommendation: manual review by a plant pathologist. No exclusion.

## 3. Duplicates and leakage (A2): see `duplicate_audit_report.md`

- **Session-level near-duplicates:** at DINOv2 cosine ≥ 0.985, 343 validation and 309 test images have a training neighbour that the hash/dHash audit did not exclude. Most are paddy_doctor burst shots of the same plant.
- This is session-level leakage that makes validation and test optimistic.
- All results are therefore also reported on a **strict validation subset** (n = 2,511) and **family-weighted**.

## 4. Image quality (A3): `stage1_audit\image_quality_train_val.csv`

| Source | Median size | Median blur (Laplacian variance) | 1% blur | Note |
|---|---|---:|---:|---|
| bd_rice8 | 1200×1600 | 525 | 92 | Aspect ratio up to 3.3 |
| paddy_doctor | 480×640 | 3,349 | 468 | Sharp, consistent |
| philippines | 224×224 | 578 | 17 | Already downscaled to 224; augmentation artefacts |
| riceleafbd | 1120×1600 | 741 | 74 | Aspect ratio up to 4.4 |
| sethy | 300×300 | **163** | **6** | Low resolution, blurry, augmented copies |

**No corrupt files:** every image was decoded and md5-verified by the original notebook.

**Each source has a distinct resolution, sharpness and capture style.** Source identity is therefore partly recognisable from image statistics alone, which is a domain-shift risk.

## 5. Model diagnosis (B)

**Feature separability** (kNN, k = 10, validation):

| Features | Accuracy | Macro-F1 |
|---|---:|---:|
| Federated EfficientNetV2-S backbone | 0.900 | 0.819 |
| Frozen DINOv2-base | 0.882 | 0.857 |

So **the federated backbone already separates the classes well**. The original model's deficit (0.851 / 0.681) sits in the **classifier head**, as the earlier head-diagnostic, FedAvg-head and CCVR experiments showed.

**Error anatomy:**
- 54% of the original model's errors are predictions of classes absent from the image's client.
- CCVR's leading errors are sethy BLB → sheath_rot (44) and → ragged_stunt (34).

**Bottleneck ranking from the evidence:**
1. **Weak or biased classifier head from federated optimization (main cause).** FedAvg head training degrades every round, while one-step FedSGD reaches 91% (see the experiments).
2. **Client heterogeneity / label skew:** 10 single-client classes. The IID control helped (88.3%), confirming this as a cause.
3. **Data and label quality:** the sheath_rot/BLB cross-source conflict, and sethy's augmentation redundancy, which inflates the weight of a few leaves.
4. **Few independent examples:** 49–70 for the rare classes.
5. **Backbone capacity:** not the main limit for the head, but DINOv2 adds complementary information for rare classes.
6. **Evaluation:** no preprocessing inconsistency found (end-to-end reproductions match). Session-level near-duplicates make absolute numbers optimistic.
