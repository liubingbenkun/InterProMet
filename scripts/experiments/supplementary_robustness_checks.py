import os
#!/usr/bin/env python3
"""Verify P0/P1 cohort/code facts and compute P2.2, P2.3, P2.4 cache-only checks on rmwlab."""
import json, glob, os
import numpy as np
import pandas as pd

base = os.environ.get("INTERPROMET_ROOT", ".")
fin = f"{base}/output/runs/aaai27_final"
out = f"{fin}/p2_checks"
os.makedirs(out, exist_ok=True)

syn = pd.read_csv(f"{fin}/exp02_b0_distance_synergy/synergy_case_effects_650m.tsv", sep="\t", keep_default_na=False)
conf_all = pd.read_csv(f"{base}/output/runs/b3f_family_heldout_cohort_layer33/interpro_pfam_disjoint_v1/confirmation_cases.tsv", sep="\t", keep_default_na=False)
conf27 = conf_all[conf_all["is_primary_confirmation"].astype(str).str.lower() == "true"]
strong225 = syn[syn["is_strong"].astype(str).str.lower() == "true"]

print("=== 1. COHORT CHECK: 27 CONF vs 225 STRONG & 128 vs 200 ===")
print("conf27 n:", len(conf27),
      "| overlap strong225:", len(set(conf27["case_id"]) & set(strong225["case_id"])),
      "| overlap syn932:", len(set(conf27["case_id"]) & set(syn["case_id"])))
print("conf27 donor_site_loss min/med:", round(float(conf27["donor_site_loss"].min()), 4), round(float(conf27["donor_site_loss"].median()), 4))
print("conf27 donor_specific_effect min/med:", round(float(conf27["donor_specific_effect"].min()), 4), round(float(conf27["donor_specific_effect"].median()), 4))
print("conf27 native_site_loss min/med:", round(float(conf27["native_site_loss"].min()), 4), round(float(conf27["native_site_loss"].median()), 4))
print("strong225 n:", len(strong225), "| pure_long(>=24):", int((strong225["is_pure_long_range"].astype(str).str.lower() == "true").sum()))

for p in glob.glob(f"{base}/output/runs/b3e*/**/selected_cases*.tsv", recursive=True)[:3]:
    sel = pd.read_csv(p, sep="\t", keep_default_na=False)
    print("selected_cases:", p, "n=", len(sel), "splits=", sel["split"].value_counts().to_dict() if "split" in sel.columns else None)
    b1_c = pd.read_csv(f"{fin}/exp04_b1_b2_bidirectional_attn_mlp/attn_mlp_l28_l33_cases.tsv", sep="\t", keep_default_na=False)
    b1_ids = set(b1_c["case_id"])
    if "split" in sel.columns:
        for sp, g in sel.groupby("split"):
            print("  b1(128) overlap with", sp, ":", len(b1_ids & set(g["case_id"])))
    print("  conf27 overlap with selected:", len(set(conf27["case_id"]) & set(sel["case_id"])))

print("\n=== 2. P2.2: STRONG 225 DELTA_CTRL & 932 MEDIAN/IQR ===")
syn["ctrl_loss_native"] = syn["site_joint_loss"] - syn["joint_specific_effect"]
st = syn[syn["is_strong"].astype(str).str.lower() == "true"]
p2_2 = {}
for name, df in [("932_all", syn), ("225_strong", st)]:
    p2_2[name] = {}
    for col in ["site_joint_loss", "ctrl_loss_native", "joint_specific_effect", "synergy_spec_native"]:
        v = df[col].astype(float)
        stat = dict(
            mean=round(float(v.mean()), 4),
            median=round(float(v.median()), 4),
            q25=round(float(v.quantile(0.25)), 4),
            q75=round(float(v.quantile(0.75)), 4),
            p90=round(float(v.quantile(0.90)), 4),
        )
        p2_2[name][col] = stat
        print(f"  {name:10s} {col:22s}: mean={stat['mean']:+.4f} med={stat['median']:+.4f} IQR=[{stat['q25']:+.4f}, {stat['q75']:+.4f}] p90={stat['p90']:+.4f}")

print("\n=== 3. P2.3: EXP04 PURE LONG-RANGE (>=24 AA) SUBSET CHECK ===")
long_ids = set(syn[syn["is_pure_long_range"].astype(str).str.lower() == "true"]["case_id"])
b1_full = pd.read_csv(f"{fin}/exp04_b1_b2_bidirectional_attn_mlp/b1_noising_results_128.tsv", sep="\t", keep_default_na=False)
b1_long = b1_full[b1_full["case_id"].isin(long_ids)]
n_long_b1 = b1_long["case_id"].nunique()
print(f"b1_noising cols: {list(b1_full.columns)} | pure-long cases: {n_long_b1}/{b1_full['case_id'].nunique()}")
vcol = [c for c in b1_full.columns if "clip" in c and "native" in c] or [c for c in b1_full.columns if "clip" in c or "frac" in c]
print("using val col:", vcol[0])
p2_3_b1 = {}
for lay in [1, 20, 29, 30, 31, 32, 33]:
    sub = b1_long[b1_long["layer"] == lay]
    row = {}
    for sc in ["partners", "target"]:
        s2 = sub[sub["scope"] == sc][vcol[0]].astype(float)
        row[sc] = round(float(s2.mean()), 4) if len(s2) else None
    p2_3_b1[f"L{lay}"] = row
    print(f"  L{lay:2d} noising (pure-long n={n_long_b1}): {row}")

# Also check denoising from b1_v2!
for p in glob.glob(f"{base}/output/runs/b1*/*/*results*.tsv", recursive=True)[:5]:
    print("  b1 denoise file:", p)
b1d_files = glob.glob(f"{base}/output/runs/b1*/*/*results*.tsv", recursive=True)
if b1d_files:
    b1d = pd.read_csv(b1d_files[0], sep="\t", keep_default_na=False)
    b1d_long = b1d[b1d["case_id"].isin(long_ids)]
    dcol = [c for c in b1d.columns if "clip" in c and "native" in c] or [c for c in b1d.columns if "clip" in c or "recov" in c or "frac" in c]
    print(f"  b1_denoise ({os.path.basename(b1d_files[0])}) pure-long n={b1d_long['case_id'].nunique()}, col={dcol[0]}")
    for lay in [1, 20, 29, 30, 31, 32, 33]:
        sub = b1d_long[b1d_long["layer"] == lay]
        row = {sc: round(float(sub[sub["scope"] == sc][dcol[0]].astype(float).mean()), 4) for sc in ["partners", "target"] if len(sub[sub["scope"] == sc])}
        print(f"  L{lay:2d} denoise (pure-long): {row}")

am = pd.read_csv(f"{fin}/exp04_b1_b2_bidirectional_attn_mlp/attn_mlp_l28_l33_cases.tsv", sep="\t", keep_default_na=False)
am_long = am[(am["case_id"].isin(long_ids)) & (am["direction"] == "denoising")]
print(f"  attn_mlp denoising pure-long (n={am_long['case_id'].nunique()} / {am['case_id'].nunique()}): comps={am['component'].unique().tolist()}")
p2_3_am = {}
for lay in [28, 29, 30, 31, 32, 33]:
    vals = {}
    for comp in am["component"].unique():
        s = am_long[(am_long["layer"] == lay) & (am_long["component"] == comp)]["effect_fraction"].astype(float)
        vals[comp] = round(float(s.mean()), 4) if len(s) else None
    p2_3_am[f"L{lay}"] = vals
    print(f"    L{lay}: {vals}")

print("\n=== 4. P2.4: L30 OR-GATE PER-CASE UNCLIPPED DISTRIBUTION ===")
b2n = pd.read_csv(f"{fin}/exp04_b1_b2_bidirectional_attn_mlp/b2_sae_accounting_noising_cases.tsv", sep="\t", keep_default_na=False)
b2n30 = b2n[(b2n["layer"] == 30) & (b2n["scope"] == "partners")].pivot(index="case_id", columns="method", values="noising_native_fraction").astype(float)
b2d_files = glob.glob(f"{base}/output/runs/b2*/*/*cases*.tsv", recursive=True) + glob.glob(f"{base}/output/runs/b2*/*/*results*.tsv", recursive=True)
print("b2 denoise files:", b2d_files[:5])
p2_4 = {}
for col in b2n30.columns:
    v = b2n30[col]
    p2_4[f"noise_{col}"] = dict(
        mean=round(float(v.mean()), 4), median=round(float(v.median()), 4),
        q25=round(float(v.quantile(0.25)), 4), q75=round(float(v.quantile(0.75)), 4),
        frac_lt_02=round(float((v < 0.20).mean()), 4), frac_gt_05=round(float((v > 0.50).mean()), 4),
    )
    print(f"  L30 noising {col:25s}: mean={v.mean():.4f} med={v.median():.4f} IQR=[{v.quantile(0.25):.4f},{v.quantile(0.75):.4f}] <0.20={(v<0.20).mean():.1%} >0.50={(v>0.50).mean():.1%}")

if b2d_files:
    b2d = pd.read_csv(b2d_files[0], sep="\t", keep_default_na=False)
    print("b2d cols:", list(b2d.columns), "methods:", b2d["method"].unique().tolist() if "method" in b2d.columns else None)
    if "layer" in b2d.columns and "scope" in b2d.columns and "method" in b2d.columns:
        dcol = [c for c in b2d.columns if ("frac" in c or "recov" in c) and "native" in c and "clip" not in c] or [c for c in b2d.columns if "frac" in c or "recov" in c]
        b2d30 = b2d[(b2d["layer"] == 30) & (b2d["scope"] == "partners")].pivot(index="case_id", columns="method", values=dcol[0]).astype(float)
        common = b2n30.index.intersection(b2d30.index)
        print(f"  Joined L30 denoise & noise common cases: {len(common)}")
        dn_sae = b2d30.loc[common, "sae_reconstruction_delta"]
        dn_res = b2d30.loc[common, "residual_delta"]
        ns_raw = b2n30.loc[common, "raw_corrupt"]
        ns_sae = b2n30.loc[common, "sae_reconstruction_delta"]
        ns_res = b2n30.loc[common, "residual_delta"]
        for thr_hi, thr_lo in [(0.50, 0.20), (0.50, 0.25), (0.40, 0.25)]:
            or_mask = (dn_sae >= thr_hi) & (dn_res >= thr_hi) & (ns_raw >= thr_hi) & (ns_sae <= thr_lo) & (ns_res <= thr_lo)
            print(f"  Strict 5-cond OR-gate (den_sae/den_res/ns_raw>={thr_hi}, ns_sae/ns_res<={thr_lo}): {int(or_mask.sum())}/{len(common)} ({or_mask.mean():.1%})")
        # Also 3-cond noising redundancy: joint > 0.50 while each single < 0.20
        red_mask = (ns_raw >= 0.50) & (ns_sae <= 0.20) & (ns_res <= 0.20)
        print(f"  Noising redundancy (ns_raw>=0.50 & ns_sae<=0.20 & ns_res<=0.20): {int(red_mask.sum())}/{len(common)} ({red_mask.mean():.1%})")
        p2_4["strict_5cond_050_020"] = f"{int(((dn_sae>=0.5)&(dn_res>=0.5)&(ns_raw>=0.5)&(ns_sae<=0.2)&(ns_res<=0.2)).sum())}/{len(common)}"
        p2_4["noising_redundancy_050_020"] = f"{int(red_mask.sum())}/{len(common)}"

print("\n=== 5. CHECK EXP05 vs EXP06 & EXP03 JACOBIAN ===")
for sname in ["exp05_l33_nonbinding_isolation.py", "exp06_l30_bidirectional_isolation.py", "exp03_b3m_recalibrate_fairness.py"]:
    hits = glob.glob(f"{base}/**/{sname}", recursive=True)
    print("  script:", hits[:1])

with open(f"{out}/p2_234_summary.json", "w") as f:
    json.dump({"p2_2": p2_2, "p2_3_b1_noising": p2_3_b1, "p2_3_attn_mlp": p2_3_am, "p2_4_l30_orgate": p2_4}, f, indent=2)
print("Saved", f"{out}/p2_234_summary.json")
