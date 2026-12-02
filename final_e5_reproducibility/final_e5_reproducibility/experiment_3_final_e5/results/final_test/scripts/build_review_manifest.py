"""Stage B: review manifest for the existing label-conflict flags. Joins each flag to its split (no test labels read; no label changed)."""
import csv, json
from pathlib import Path
BS = chr(92); norm = lambda s: s.lower().replace(BS, "/")
R = Path(r"D:\rice"); B = R / "outputs/model_improvement_research/experiments/E5_final_test_20261021"
split = {}
for r in csv.DictReader(open(R / "splits/combined_rice_datasets/combined_manifest.csv", encoding="utf-8")):
    for k in (r["image_path"], r["source"] + "/" + r["rel_path"]):
        split[norm(k)] = r["split"]
rows = list(csv.DictReader(open(R / "outputs/model_improvement_research/label_conflict_audit.csv", encoding="utf-8")))
out = []
for r in rows:
    s = split.get(norm(r["image_id"]), "UNMATCHED")
    out.append(dict(image_id=r["image_id"], source=r["source"], split=s, assigned_label=r["canonical_label"], flag_reason=r["reason"],
                    flag_confidence=r["confidence"], evidence=r["evidence"], provenance="outputs/model_improvement_research/label_conflict_audit.csv (Stage-1 DINOv2 audit, training-image screen)",
                    reviewer_decision="NOT AVAILABLE (no qualified manual review performed)",
                    test_inclusion="not applicable: not a test image" if s != "test" else "UNCHANGED under frozen policy"))
with open(B / "label_review_manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
cnt = {}
for o in out:
    cnt[(o["flag_confidence"], o["split"])] = cnt.get((o["flag_confidence"], o["split"]), 0) + 1
summary = dict(n_flags=len(out), by_confidence_and_split={f"{k[0]}|{k[1]}": v for k, v in sorted(cnt.items())},
               n_test_images_flagged=sum(o["split"] == "test" for o in out), unmatched=sum(o["split"] == "UNMATCHED" for o in out))
print(json.dumps(summary))
(B / "preflight" / "label_review_summary.json").write_text(json.dumps(summary, indent=2))
