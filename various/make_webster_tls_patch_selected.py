#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Patch selected TLS with in-place Webster greens.

- Reads one CSV produced by webster_inputs_from_traci.py
  (e.g., webster_phase_summary_peak.csv or ..._representative.csv).
- Starts SUMO (TraCI) to fetch the CURRENT active TLS programs (states + durations).
- For the selected TLS only:
    * Keep the original phase sequence and all non-green (clearance) phases as-is.
    * Compute target cycle C_target = CSV[C_clamped].
    * Compute L_orig from the current program as the sum of durations of NON-GREEN phases.
    * Set G_target = max(0, C_target - L_orig).
    * Distribute G_target across GREEN phases using CSV split_share_raw.
    * Enforce min/max per green; if sum(min) > G_target, expand cycle: C_out = sum(min) + L_orig.
- Writes an additional file containing ONLY the patched tlLogic blocks.

Usage (Windows one-liner):
  python make_webster_tls_patch_selected.py ^
    --sumocfg "C:\...\Cartagena.sumocfg" ^
    --sumo-bin "C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe" ^
    --csv "C:\...\webster_phase_summary_peak.csv" ^
    --tls "alameda,bastarreche,maristas,plazaesp,poli" ^
    --min-green 10 --max-green 60 ^
    --strategy keep-zero-split-original ^
    --out "C:\...\webster_tls_patch_selected.add.xml" ^
    --verbose
"""

import argparse, os, sys, csv
from collections import defaultdict

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumocfg", required=True, help="Path to .sumocfg")
    ap.add_argument("--sumo-bin", default="sumo-gui", help="sumo-gui or full path to sumo-gui.exe")
    ap.add_argument("--csv", required=True, help="CSV from step 2 (peak or representative)")
    ap.add_argument("--tls", required=True, help="Comma-separated TLS ids to patch (e.g., alameda,bastarreche,maristas,plazaesp,poli)")
    ap.add_argument("--min-green", type=float, default=10.0)
    ap.add_argument("--max-green", type=float, default=60.0)
    ap.add_argument("--strategy", choices=["keep-zero-split-original","force-min-green"], default="keep-zero-split-original",
                    help="What to do if a CSV split is ~0 for a green phase")
    ap.add_argument("--out", default="webster_tls_patch_selected.add.xml")
    ap.add_argument("--step-length", type=float, default=1.0)
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args()

def ensure_traci():
    try:
        import traci, sumolib  # noqa
    except ImportError:
        tools = os.path.join(os.environ.get("SUMO_HOME",""), "tools")
        if tools and os.path.isdir(tools):
            sys.path.append(tools)
        import traci, sumolib  # noqa

def start_sumo(bin_path, sumocfg, step_len):
    import traci
    traci.start([bin_path, "-c", sumocfg, "--step-length", str(step_len)])
    return traci

def load_csv_grouped(csv_path):
    """Return {tls_id: [rows sorted by phase_idx]}, numeric fields parsed."""
    grouped = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            # numeric fields we use
            row["phase_idx"] = int(float(row["phase_idx"]))
            for k in ("G_sec","L_sec","C_clamped","split_share_raw","y_i"):
                if k in row and row[k] != "":
                    row[k] = float(row[k])
            grouped[row["tls_id"]].append(row)
    for tls in grouped:
        grouped[tls].sort(key=lambda x: x["phase_idx"])
    return grouped

def fetch_program(traci, tls_id):
    """Return (phases) list of objects with .state and .duration, for active program of tls_id."""
    defs = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls_id)
    if not defs:
        return []
    return defs[0].getPhases()

def is_green_state(state):
    return any(ch in ("G","g") for ch in state)

def build_patch_block(tls_id, phases, csv_rows, gmin, gmax, strategy, verbose=False):
    """
    phases: current program phases (state+duration)
    csv_rows: rows for this tls (phase_idx, split_share_raw, C_clamped, etc.)
    Returns (xml_block_str, info_dict) or (None, {"reason": ...}) if skipped.
    """
    if not phases or not csv_rows:
        return None, {"tls": tls_id, "reason": "no_phases_or_no_csv"}

    # Map CSV rows by phase_idx
    csv_by_idx = {r["phase_idx"]: r for r in csv_rows}

    # Identify green indices in current program
    green_idxs = [i for i,p in enumerate(phases) if is_green_state(p.state)]
    if not green_idxs:
        return None, {"tls": tls_id, "reason": "no_green_phases_in_program"}

    # Compute L_orig as sum of durations of NON-GREEN phases
    L_orig = sum(float(p.duration) for i,p in enumerate(phases) if i not in green_idxs)
    # Take C_target from CSV (assume same across rows, fallback to first)
    C_target = csv_rows[0].get("C_clamped", (csv_rows[0].get("G_sec", 0.0) + csv_rows[0].get("L_sec", 0.0)))
    # Target usable green time
    G_target = max(0.0, float(C_target) - float(L_orig))

    # Raw shares for ONLY those green phases that appear in the CSV
    # If a green phase has no CSV row, we keep its original duration.
    shares = {}
    for idx in green_idxs:
        r = csv_by_idx.get(idx)
        if r is None:
            continue
        shares[idx] = max(0.0, float(r["split_share_raw"]))  # non-negative

    sum_shares = sum(shares.values())

    # Strategy for near-zero shares
    # Consider "near-zero" if share < 1e-6
    greens_new = {}

    # First assign raw greens proportional to shares
    if sum_shares > 0 and G_target > 0:
        for idx, sh in shares.items():
            if sh < 1e-6 and strategy == "keep-zero-split-original":
                # keep original for zero-share phases
                continue
            greens_new[idx] = sh / sum_shares * G_target

    # Apply min/max bounds for the greens we will modify
    fixed = {}
    free = {}
    for idx in list(greens_new.keys()):
        g = greens_new[idx]
        if g <= gmin:
            fixed[idx] = gmin
        elif g >= gmax:
            fixed[idx] = gmax
        else:
            free[idx] = g

    # Sum minima; see if we need to expand cycle
    sum_fixed = sum(fixed.values())
    if sum_fixed > G_target:
        # Expand: set greens = fixed + (unchanged phases remain original)
        greens_out = {**fixed}
        # Remove free ones (they become 0 extra over original)
        for idx in list(free.keys()):
            greens_out[idx] = 0.0
        C_out = sum_fixed + L_orig
    else:
        # Distribute remaining G among free proportionally
        G_rem = G_target - sum_fixed
        sum_free_raw = sum(free.values())
        greens_out = {**fixed}
        if sum_free_raw > 0:
            for idx, g in free.items():
                greens_out[idx] = g * (G_rem / sum_free_raw)
        # Greens without CSV row remain original
        C_out = C_target  # matched to target cycle via L_orig

    # Build XML tlLogic with in-place durations:
    lines = [f'  <tlLogic id="{tls_id}" type="static" programID="webster_peak" offset="0">']
    for i, p in enumerate(phases):
        if i in greens_out:
            dur = max(0.0, float(greens_out[i]))
        elif i in green_idxs and i in csv_by_idx:
            # green but no computed value (e.g., share ~0 and keep-original strategy)
            if strategy == "force-min-green":
                dur = float(max(gmin, min(gmax, 0.0)))
            else:
                dur = float(p.duration)  # keep original
        else:
            # non-green or green not in CSV: keep original duration
            dur = float(p.duration)
        lines.append(f'    <phase duration="{dur:.1f}" state="{p.state}"/>')
    lines.append("  </tlLogic>")
    block = "\n".join(lines)

    info = {"tls": tls_id, "greens_modified": len(greens_out), "C_out": float(C_out), "L_orig": float(L_orig), "G_target": float(G_target)}
    if sum_fixed > G_target:
        info["note"] = "expanded_cycle_due_to_min_greens"
    return block, info

def write_additional(path, blocks):
    with open(path, "w", encoding="utf-8") as f:
        f.write("<additional>\n")
        for b in blocks:
            f.write(b + "\n")
        f.write("</additional>\n")

def main():
    args = parse_args()
    ensure_traci()
    traci = start_sumo(args.sumo_bin, args.sumocfg, args.step_length)

    wanted = [s.strip() for s in args.tls.split(",") if s.strip()]
    if not wanted:
        raise SystemExit("No TLS ids provided via --tls")

    csv_group = load_csv_grouped(args.csv)

    blocks = []
    reports = []
    for tls_id in wanted:
        phases = fetch_program(traci, tls_id)
        if not phases:
            reports.append({"tls": tls_id, "error": "no_active_program_found"})
            continue
        csv_rows = csv_group.get(tls_id, [])
        if not csv_rows:
            reports.append({"tls": tls_id, "error": "no_csv_rows_found"})
            continue

        block, info = build_patch_block(
            tls_id, phases, csv_rows,
            gmin=args.min_green, gmax=args.max_green,
            strategy=args.strategy, verbose=args.verbose
        )
        if block is None:
            reports.append(info)
        else:
            blocks.append(block)
            reports.append(info)

    traci.close(False)

    if len(blocks) == 0:
        raise SystemExit("Refusing to write: 0 tlLogic blocks generated (check --tls ids and CSV).")

    write_additional(args.out, blocks)

    print(f"[OK] Wrote {args.out} with {len(blocks)} patched tlLogic blocks")
    for r in reports:
        print("[INFO]", r)

if __name__ == "__main__":
    main()
