# -*- coding: utf-8 -*-
"""
Fixed: (1) stop at END even if vehicles remain; (2) correct tuple order from
traci.trafficlight.getControlledLinks (incoming, outgoing, viaInternal).
Counts flows per TLS-controlled link; emits CSV for counts and phase states.
"""

import os, sys, csv
from collections import defaultdict

# ---------- USER SETTINGS ----------
SUMO_BINARY = "sumo-gui"          # or "sumo"
SUMOCFG     = "cartagenaTL.sumocfg"
BEGIN       = 53100                # e.g., 14:45
END         = 57700                # e.g., 16:00
WARMUP      = 900                  # 15 min warm-up
TLS_FILTER  = None                 # e.g., {"TLS_01","TLS_02"} or None for all
COUNT_GREEN_CHARS = set("Gg")      # which chars are considered green
# ---------- END USER SETTINGS ----------

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
else:
    print("ERROR: Please set SUMO_HOME environment variable.")
    sys.exit(1)

import traci
import sumolib

def build_tls_maps():
    """
    Returns:
      pair_to_links: maps *lane* transitions to (tlsID, linkIndex)
                     keys include (incoming -> viaInternal) and (viaInternal -> outgoing),
                     plus a conservative fallback (incoming -> outgoing edge pair)
      tls_phases:    tlsID -> list of {'index','duration','state'}
      tls_green:     tlsID -> list[ set(linkIndicesGreenInPhase) ]
      tls_links_meta: (tlsID, linkIndex) -> list of (incoming, outgoing, viaInternal)
      tls_inventory: list of [tlsID, nLinks, nPhases, activeProgramID]
    """
    pair_to_links = defaultdict(list)
    tls_phases, tls_green, tls_links_meta = {}, {}, {}
    tls_inventory = []

    tls_ids = list(traci.trafficlight.getIDList())
    if TLS_FILTER:
        tls_ids = [t for t in tls_ids if t in TLS_FILTER]

    for tls in tls_ids:
        active_prog = traci.trafficlight.getProgram(tls)

        # Controlled links: list of  lists of tuples (inLane, outLane, viaInternalLane)
        controlled = traci.trafficlight.getControlledLinks(tls)
        for link_idx, variants in enumerate(controlled):
            # Store mapping variants for later inspection
            tls_links_meta[(tls, link_idx)] = list(variants)

            for (incoming, outgoing, via) in variants:
                # Primary: count when vehicle ENTERS the internal lane (incoming -> via)
                if via:
                    pair_to_links[(incoming, via)].append((tls, link_idx))
                    # Secondary: count when vehicle LEAVES the internal lane (via -> outgoing)
                    pair_to_links[(via, outgoing)].append((tls, link_idx))
                else:
                    # Rare case: no internal lane; fall back to incoming -> outgoing
                    pair_to_links[(incoming, outgoing)].append((tls, link_idx))

        # Phase definitions (prefer the active program)
        progs = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls)
        prog_def = None
        for p in progs:
            if p.programID == active_prog:
                prog_def = p
                break
        if prog_def is None:
            prog_def = progs[0]

        phases = []
        greens = []
        for idx, ph in enumerate(prog_def.phases):
            phases.append({"index": idx, "duration": ph.duration, "state": ph.state})
            greens.append({i for i, ch in enumerate(ph.state) if ch in COUNT_GREEN_CHARS})

        tls_phases[tls] = phases
        tls_green[tls] = greens
        tls_inventory.append([tls, len(controlled), len(phases), active_prog])

    return pair_to_links, tls_phases, tls_green, tls_links_meta, tls_inventory

def run_and_count():
    # Build command; also override begin/end just in case
    sumo_cmd = [SUMO_BINARY, "-c", SUMOCFG, "--begin", str(BEGIN), "--end", str(END)]
    traci.start(sumo_cmd)
    try:
        (pair_to_links, tls_phases, tls_green,
         tls_links_meta, tls_inventory) = build_tls_maps()

        print(f"[INFO] Found {len(tls_inventory)} TLS:")
        for tlsID, nLinks, nPh, prog in tls_inventory:
            print(f"  - {tlsID}: {nLinks} links, {nPh} phases, active program '{prog}'")

        t0 = BEGIN + WARMUP
        t1 = END

        prev_lane = {}
        prev_edge = {}
        link_counts = defaultdict(int)

        while True:
            sim_t = traci.simulation.getTime()
            if sim_t >= END:
                # Hard stop: do not step past END
                break

            traci.simulationStep()

            # purge arrived
            for vid in traci.simulation.getArrivedIDList():
                prev_lane.pop(vid, None)
                prev_edge.pop(vid, None)

            # track lane and edge transitions
            for vid in traci.vehicle.getIDList():
                try:
                    lane_now = traci.vehicle.getLaneID(vid)
                    edge_now = traci.vehicle.getRoadID(vid)
                except traci.TraCIException:
                    continue
                if not lane_now:
                    continue

                lane_prev = prev_lane.get(vid)
                prev_lane[vid] = lane_now

                if sim_t < t0 or sim_t >= t1:
                    # still learn prev_lane but don't count
                    prev_edge[vid] = edge_now
                    continue

                if lane_prev:
                    key = (lane_prev, lane_now)
                    # lane-level match (preferred)
                    if key in pair_to_links:
                        for (tls, link_idx) in pair_to_links[key]:
                            link_counts[(tls, link_idx)] += 1
                    else:
                        # ultra-conservative fallback: edge-level transition
                        edge_prev = prev_edge.get(vid)
                        if edge_prev:
                            key_e = (edge_prev, edge_now)
                            # Build an edge-level index on the fly from the lane-level one
                            # (cheap check: iterate over lane-level keys sharing these edges)
                            # This path is rare and only here to salvage unusual geometries.
                            for (l_from, l_to), pairs in pair_to_links.items():
                                if l_from.startswith(edge_prev) and l_to.startswith(edge_now):
                                    for (tls, link_idx) in pairs:
                                        link_counts[(tls, link_idx)] += 1

                prev_edge[vid] = edge_now

        # Prepare outputs
        count_seconds = max(1, t1 - t0)
        rows = []
        for (tls, link_idx), cnt in sorted(link_counts.items()):
            vph = cnt * 3600.0 / count_seconds
            variants = tls_links_meta.get((tls, link_idx), [])
            # NOTE: actual order is (incoming, outgoing, viaInternal)
            triples = ";".join([f"{a}|{b}|{c}" for (a, b, c) in variants])
            phases_green = [i for i, s in enumerate(tls_green[tls]) if link_idx in s]
            rows.append({
                "tlsID": tls,
                "linkIndex": link_idx,
                "veh": cnt,
                "veh_per_h": f"{vph:.2f}",
                "lane_triples_in_out_via": triples,
                "green_in_phases": ",".join(map(str, phases_green)),
            })

        return rows, tls_phases, tls_inventory, (t0, t1)

    finally:
        traci.close(False)

def write_csv(rows, tls_phases, tls_inventory,
              out_counts="counts_by_link.csv",
              out_phases="phases_by_tls.csv",
              out_tls="tls_inventory.csv",
              t0_t1=None):
    # counts per link
    with open(out_counts, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "tlsID","linkIndex","veh","veh_per_h",
            "lane_triples_in_out_via","green_in_phases"
        ])
        w.writeheader()
        for r in rows: w.writerow(r)

    # phase table
    with open(out_phases, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tlsID","phaseIndex","duration_in_cfg","state_string"])
        for tls, plist in tls_phases.items():
            for ph in plist:
                w.writerow([tls, ph["index"], ph["duration"], ph["state"]])

    # tls inventory
    with open(out_tls, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tlsID","nControlledLinks","nPhases","activeProgramID"])
        for row in tls_inventory:
            w.writerow(row)

    if t0_t1:
        print(f"[INFO] Counted from t={t0_t1[0]} to t={t0_t1[1]}  "
              f"({t0_t1[1]-t0_t1[0]} s)")

if __name__ == "__main__":
    rows, tls_phases, tls_inventory, t0_t1 = run_and_count()
    write_csv(rows, tls_phases, tls_inventory, t0_t1=t0_t1)
    print("Done. Wrote counts_by_link.csv, phases_by_tls.csv, tls_inventory.csv")
