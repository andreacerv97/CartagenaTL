#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_webster_tls_from_peak_v2.py
- Reads webster_phase_summary_peak.csv
- Starts SUMO (TraCI) to get the ACTIVE TLS program and phase states
- Uses ONLY phases with real greens (state contains 'G' or 'g')
- Computes greens with min/max and renormalization; expands cycle if needed
- Writes webster_tls_peak.add.xml (GREEN -> AMBER -> ALL-RED per green phase)
"""

import argparse, os, sys, csv
from collections import defaultdict

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumocfg", required=True, help="Path to .sumocfg")
    ap.add_argument("--sumo-bin", default="sumo", help="sumo or sumo-gui")
    ap.add_argument("--csv", default="webster_phase_summary_peak.csv")
    ap.add_argument("--min-green", type=float, default=10.0)
    ap.add_argument("--max-green", type=float, default=60.0)
    ap.add_argument("--amber", type=float, default=3.0)
    ap.add_argument("--allred", type=float, default=1.0)
    ap.add_argument("--out", default="webster_tls_peak.add.xml")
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

def start_sumo(sumo_bin, sumocfg, step_length):
    import traci
    traci.start([sumo_bin, "-c", sumocfg, "--step-length", str(step_length)])
    return traci

def load_peak_csv(csv_path):
    grouped = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            row["phase_idx"] = int(float(row["phase_idx"]))
            for k in ("G_sec","L_sec","split_share_raw"):
                row[k] = float(row[k])
            grouped[row["tls_id"]].append(row)
    for tls in grouped:
        grouped[tls].sort(key=lambda x: x["phase_idx"])
    return grouped

def fetch_phase_states(traci):
    tls2states = {}
    ids = list(traci.trafficlight.getIDList())
    for tls in ids:
        defs = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls)
        if not defs:
            tls2states[tls] = []
            continue
        phases = defs[0].getPhases()
        tls2states[tls] = [p.state for p in phases]
    return tls2states

def is_green_state(state):  # true green?
    return any(ch in ("G","g") for ch in state)

def amber_from(state):
    return "".join("y" if ch in ("G","g") else ch for ch in state)

def allred_of_len(n):
    return "r"*n

def compute_greens(rows, gmin, gmax):
    """
    rows: list of CSV rows FOR TRUE-GREEN phases only (same tls).
    Returns greens{phase_idx: g}, G_eff, C_out
    """
    if not rows:
        return {}, 0.0, 0.0
    G = rows[0]["G_sec"]; L = rows[0]["L_sec"]
    # raw greens by shares
    raw = {r["phase_idx"]: r["split_share_raw"] * G for r in rows}

    fixed, free = {}, {}
    for pidx, g in raw.items():
        if g <= gmin: fixed[pidx] = gmin
        elif g >= gmax: fixed[pidx] = gmax
        else: free[pidx] = g

    sum_fixed = sum(fixed.values())
    greens = {}

    if sum_fixed > G:
        # expand cycle to satisfy minima
        greens.update(fixed)
        for pidx in free: greens[pidx] = 0.0
        G_eff = sum(greens.values())
        C_out = G_eff + L
        return greens, G_eff, C_out

    # distribute remaining among free in proportion to raw
    G_rem = G - sum_fixed
    sum_free_raw = sum(free.values())
    if sum_free_raw > 0:
        for pidx, g in free.items():
            greens[pidx] = g * (G_rem / sum_free_raw)
    for pidx, g in fixed.items():
        greens[pidx] = g

    C_out = G + L
    return greens, G, C_out

def build_tllogic_block(tls_id, phase_states, green_phase_idxs, greens, amber_s, allred_s):
    lines = [f'  <tlLogic id="{tls_id}" type="static" programID="webster_peak" offset="0">']
    for pidx in green_phase_idxs:
        st = phase_states[pidx]
        n = len(st)
        g = max(0.0, float(greens.get(pidx, 0.0)))
        lines.append(f'    <phase duration="{g:.1f}" state="{st}"/>')
        lines.append(f'    <phase duration="{amber_s:.1f}" state="{amber_from(st)}"/>')
        lines.append(f'    <phase duration="{allred_s:.1f}" state="{allred_of_len(n)}"/>')
    lines.append("  </tlLogic>")
    return "\n".join(lines)

def write_additional(path, blocks):
    with open(path, "w", encoding="utf-8") as f:
        f.write("<additional>\n")
        for b in blocks:
            f.write(b+"\n")
        f.write("</additional>\n")
    print(f"[OK] Wrote {path} with {len(blocks)} tlLogic blocks")

def main():
    args = parse_args()
    ensure_traci()
    traci = start_sumo(args.sumo_bin, args.sumocfg, args.step_length)

    tls_rows = load_peak_csv(args.csv)
    tls_states = fetch_phase_states(traci)

    blocks = []
    for tls_id, rows in tls_rows.items():
        states = tls_states.get(tls_id, [])
        if not states:
            print(f"[WARN] TLS {tls_id}: no phase states; skipped")
            continue

        # Keep ONLY rows whose phase_idx is a TRUE GREEN phase
        green_phase_idxs = [i for i, st in enumerate(states) if is_green_state(st)]
        rows_map = {r["phase_idx"]: r for r in rows}
        rows_green = [rows_map[p] for p in green_phase_idxs if p in rows_map]

        if not rows_green:
            print(f"[WARN] TLS {tls_id}: no green rows found in CSV; skipped")
            continue

        greens, G_eff, C_out = compute_greens(rows_green, args.min_green, args.max_green)
        if args.verbose:
            G = rows_green[0]["G_sec"]; L = rows_green[0]["L_sec"]
            print(f"[INFO] {tls_id}: greens={len(rows_green)} | G={G:.1f}s L={L:.1f}s -> G_eff={G_eff:.1f}s C_out={C_out:.1f}s")

        block = build_tllogic_block(tls_id, states, green_phase_idxs, greens, args.amber, args.allred)
        blocks.append(block)

    traci.close(False)
    write_additional(args.out, blocks)

if __name__ == "__main__":
    main()
