#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build Webster-ready inputs from a 24h SUMO run without detectors.
Counts vehicles crossing each TLS movement by:
  - Prefer: entries into via-lanes (internal lanes) for each controlled connection
  - Fallback: if no via-lane -> entries into 'to' lane where previous lane was the 'from' lane

Outputs two CSVs:
  1) webster_phase_summary_peak.csv
  2) webster_phase_summary_representative.csv

Each CSV row = one phase at one TLS with:
  tls_id, phase_idx, crit_from_lane, vias, v_crit_vehph, lanes_crit, s_crit_pcuh,
  y_i, sum_y_tls, m_phases, L_sec, C_star, C_clamped, G_sec, split_share_raw
"""

import argparse
import os
import sys
from collections import defaultdict

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sumocfg", required=True, help="Path to .sumocfg")
    ap.add_argument("--sumo-bin", default="sumo", help="sumo or sumo-gui")
    ap.add_argument("--step-length", type=float, default=1.0, help="Simulation step length (s)")
    ap.add_argument("--sat-per-lane", type=int, default=1600, help="Saturation flow per lane (pcu/h)")
    ap.add_argument("--min-green", type=float, default=10.0, help="Recommended min green (s) for later use")
    ap.add_argument("--max-green", type=float, default=60.0, help="Recommended max green (s) for later use")
    ap.add_argument("--cycle-min", type=float, default=60.0, help="Cycle clamp min (s)")
    ap.add_argument("--cycle-max", type=float, default=180.0, help="Cycle clamp max (s)")
    ap.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    ap.add_argument("--end", type=float, default=None, help="End time (s); default uses simulation end")
    ap.add_argument("--verbose", action="store_true", help="Print extra info")
    return ap.parse_args()

def ensure_traci():
    try:
        import traci  # noqa
        import sumolib  # noqa
    except ImportError:
        if "SUMO_HOME" in os.environ:
            tools = os.path.join(os.environ["SUMO_HOME"], "tools")
            sys.path.append(tools)
        import traci  # noqa
        import sumolib  # noqa
    return

def start_sumo(sumo_bin, sumocfg, step_length, start_time):
    import traci
    cmd = [sumo_bin, "-c", sumocfg, "--step-length", str(step_length)]
    if start_time and start_time > 0:
        cmd += ["--begin", str(start_time)]
    traci.start(cmd)
    return traci

def build_tls_structures(traci, verbose=False):
    """
    Returns:
      tls_ids: [tls]
      link_triples: {tls: [ [(from, via, to), ...] per linkIndex ]}  # from getControlledLinks
      phase_states: {tls: [stateString per phase]}                   # from getCompleteRedYellowGreenDefinition
      phase_to_triples: {tls: {phase_idx: [(from, via, to), ...]}}   # derived by state green positions
    """
    tls_ids = list(traci.trafficlight.getIDList())
    if verbose:
        print(f"[INFO] Found {len(tls_ids)} traffic lights")

    link_triples = {}
    phase_states = {}
    phase_to_triples = {}

    for tls in tls_ids:
        # link_triples indexed by linkIndex (length = len(stateString))
        link_triples[tls] = traci.trafficlight.getControlledLinks(tls)
        # program definition(s). We pick the currently active one; index 0 is fine in practice.
        defs = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls)
        if not defs:
            phase_states[tls] = []
            phase_to_triples[tls] = {}
            continue
        # choose the active logic (first element is the current one in most cases)
        logic = defs[0]
        phases = logic.getPhases()
        phase_states[tls] = [p.state for p in phases]

        # map: phase -> linkIndices with green
        phase_to_triples[tls] = {}
        for pidx, state in enumerate(phase_states[tls]):
            green_indices = [i for i, ch in enumerate(state) if ch in ("G", "g")]
            triples = []
            for gi in green_indices:
                if gi < len(link_triples[tls]):
                    for (fr, via, to) in link_triples[tls][gi]:
                        triples.append((fr, via, to))
            phase_to_triples[tls][pidx] = triples

        if verbose:
            total_conns = sum(len(lst) for lst in link_triples[tls])
            print(f"[INFO] TLS {tls}: {len(phase_states[tls])} phases, "
                  f"{len(link_triples[tls])} linkIndices, ~{total_conns} controlled connections")

    return tls_ids, link_triples, phase_states, phase_to_triples

def run_and_count(args):
    ensure_traci()
    traci = start_sumo(args.sumo_bin, args.sumocfg, args.step_length, args.start)

    tls_ids, link_triples, phase_states, phase_to_triples = build_tls_structures(traci, args.verbose)

    # Precompute sets for counting
    # via-based counters
    tls_vias = {tls: set() for tls in tls_ids}
    # for fallback: group triples without via by (tls, from, to)
    no_via_triples = []  # list of (tls, fromLane, toLane)

    for tls in tls_ids:
        for linkidx_triples in link_triples[tls]:
            for (fr, via, to) in linkidx_triples:
                if via:
                    tls_vias[tls].add(via)
                else:
                    no_via_triples.append((tls, fr, to))

    if args.verbose:
        total_vias = sum(len(s) for s in tls_vias.values())
        print(f"[INFO] Counting on {total_vias} via-lanes; "
              f"fallback connections without via: {len(no_via_triples)}")

    # Initialize storage
    prev_ids_via = {via: set() for tls in tls_ids for via in tls_vias[tls]}
    prev_ids_to  = {}  # toLane -> set(veh) seen on it last step (for fallback)
    prev_lane_of_veh = {}  # vehID -> last laneID (for fallback)

    hourly_counts_by_triple = defaultdict(lambda: defaultdict(int))  # [hour][(tls, fr, via_or_empty, to)] -> veh
    hourly_tls_total = defaultdict(lambda: defaultdict(int))         # [hour][tls] -> veh

    # Main sim loop
    end_time = args.end
    import traci as tr
    while tr.simulation.getMinExpectedNumber() > 0:
        tr.simulationStep()
        t = tr.simulation.getTime()
        if end_time is not None and t >= end_time:
            break
        hr = int(t // 3600)

        # 1) VIA-LANE counting (preferred)
        for tls in tls_ids:
            for via in tls_vias[tls]:
                now = set(tr.lane.getLastStepVehicleIDs(via))
                new = now - prev_ids_via[via]
                n = len(new)
                if n:
                    # Find all (fr,to) triples that use this via to attribute counts
                    for linkidx_triples in link_triples[tls]:
                        for (fr, v, to) in linkidx_triples:
                            if v == via:
                                hourly_counts_by_triple[hr][(tls, fr, via, to)] += len(new)
                                hourly_tls_total[hr][tls] += len(new)
                    # Note: normally a via belongs to exactly one (fr,to)
                prev_ids_via[via] = now

        # 2) FALLBACK counting (no internal via): detect entries into 'to' from 'from'
        #    We need new entries on 'to' lane and check their previous lane.
        #    Prepare current to-lane sets once per step:
        tolanes_now = {}
        for (tls, fr, to) in no_via_triples:
            if to not in tolanes_now:
                tolanes_now[to] = set(tr.lane.getLastStepVehicleIDs(to))

        for (tls, fr, to) in no_via_triples:
            prev_to = prev_ids_to.get(to, set())
            now_to = tolanes_now[to]
            new_to = now_to - prev_to
            # attribute only those that came from 'fr'
            cnt = 0
            for vid in new_to:
                if prev_lane_of_veh.get(vid) == fr:
                    cnt += 1
            if cnt:
                hourly_counts_by_triple[hr][(tls, fr, "", to)] += cnt
                hourly_tls_total[hr][tls] += cnt
            prev_ids_to[to] = now_to

        # 3) Update prev lane per vehicle (for next step fallback)
        for vid in tr.vehicle.getIDList():
            try:
                prev_lane_of_veh[vid] = tr.vehicle.getLaneID(vid)
            except tr.TraCIException:
                pass

    traci.close(False)
    return tls_ids, phase_states, phase_to_triples, hourly_counts_by_triple, hourly_tls_total

def pick_design_hours(hourly_tls_total):
    hours = sorted(hourly_tls_total.keys())
    net_per_hour = {h: sum(hourly_tls_total[h].values()) for h in hours}
    if not net_per_hour:
        raise RuntimeError(
            "No hourly counts collected. "
            "Possible causes: no vehicles in the scenario, no signalized connections, "
            "or step length too large for very short internal lanes. "
            "Try --step-length 0.2 and ensure your .sumocfg loads the correct routes."
        )
    peak_hour = max(net_per_hour, key=net_per_hour.get)
    avg = sum(net_per_hour.values()) / len(net_per_hour)
    representative_hour = min(net_per_hour, key=lambda h: abs(net_per_hour[h] - avg))
    return peak_hour, representative_hour, net_per_hour, avg

def build_phase_summary_for_hour(hour, tls_ids, phase_to_triples, hourly_counts_by_triple,
                                 sat_per_lane, cycle_min, cycle_max):
    from collections import defaultdict as dd
    rows = []
    sum_y_tls = dd(float)
    phase_info = dd(dict)

    # First pass: compute y_i per phase (critical from-lane within that phase)
    for tls in tls_ids:
        for pidx, triples in phase_to_triples[tls].items():
            # aggregate by FROM lane within this phase
            count_by_from = dd(int)
            vias_strs = set()
            for (fr, via, to) in triples:
                v = hourly_counts_by_triple.get(hour, {}).get((tls, fr, via, to), 0)
                count_by_from[fr] += v
                if via:
                    vias_strs.add(via)
            if count_by_from:
                crit_fr, v_crit = max(count_by_from.items(), key=lambda kv: kv[1])
                lanes_crit = 1  # one lane id == one lane
                s_crit = sat_per_lane * lanes_crit
                y_i = (v_crit / s_crit) if s_crit > 0 else 0.0
            else:
                crit_fr, v_crit, lanes_crit, s_crit, y_i = ("", 0, 1, sat_per_lane, 0.0)

            phase_info[tls][pidx] = dict(
                tls_id=tls,
                phase_idx=pidx,
                crit_from_lane=crit_fr,
                vias=";".join(sorted(vias_strs)) if vias_strs else "",
                v_crit_vehph=v_crit,
                lanes_crit=lanes_crit,
                s_crit_pcuh=s_crit,
                y_i=y_i,
                m_phases=0, L_sec=0.0, C_star=0.0, C_clamped=0.0, G_sec=0.0, split_share_raw=0.0
            )
            sum_y_tls[tls] += y_i

    # Second pass: Webster helpers per TLS
    for tls in tls_ids:
        m = len(phase_info[tls])
        # If a TLS has no green phases (very rare), skip
        if m == 0:
            continue
        L = 6.0 * m  # ≈ 2s start-up + 4s intergreen per phase (3 amber + 1 all-red)
        Y = sum_y_tls[tls]
        C_star = (1.5 * L + 5.0) / max(1e-6, (1.0 - Y))
        C = min(max(C_star, cycle_min), cycle_max)
        G = max(0.0, C - L)
        denom = sum(info["y_i"] for info in phase_info[tls].values()) or 1.0

        for pidx, info in phase_info[tls].items():
            share = info["y_i"] / denom
            info.update(
                m_phases=m, L_sec=L, C_star=C_star, C_clamped=C, G_sec=G, split_share_raw=share
            )
            rows.append(info)

    return rows

def write_csv(path, rows):
    import csv
    if not rows:
        print(f"[WARN] No rows to write for {path}")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[OK] Wrote {path} ({len(rows)} rows)")

def main():
    args = parse_args()
    (tls_ids, phase_states, phase_to_triples,
     hourly_counts_by_triple, hourly_tls_total) = run_and_count(args)

    if len(tls_ids) == 0:
        raise RuntimeError("No traffic lights found in the network. Check your .net.xml and .sumocfg.")

    peak_hour, rep_hour, net_per_hour, avg_total = pick_design_hours(hourly_tls_total)
    print(f"[INFO] Selected hours -> peak: {peak_hour}, representative: {rep_hour} "
          f"(24h avg across TLS connections = {avg_total:.1f})")

    peak_rows = build_phase_summary_for_hour(
        hour=peak_hour,
        tls_ids=tls_ids,
        phase_to_triples=phase_to_triples,
        hourly_counts_by_triple=hourly_counts_by_triple,
        sat_per_lane=args.sat_per_lane,
        cycle_min=args.cycle_min,
        cycle_max=args.cycle_max
    )

    rep_rows = build_phase_summary_for_hour(
        hour=rep_hour,
        tls_ids=tls_ids,
        phase_to_triples=phase_to_triples,
        hourly_counts_by_triple=hourly_counts_by_triple,
        sat_per_lane=args.sat_per_lane,
        cycle_min=args.cycle_min,
        cycle_max=args.cycle_max
    )

    write_csv("webster_phase_summary_peak.csv", peak_rows)
    write_csv("webster_phase_summary_representative.csv", rep_rows)

    # Debug: write hour totals
    import csv
    with open("hourly_tls_totals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hour", "total_tls_crossings"])
        for h in sorted(net_per_hour):
            w.writerow([h, net_per_hour[h]])
    print("[OK] Wrote hourly_tls_totals.csv")

if __name__ == "__main__":
    main()

