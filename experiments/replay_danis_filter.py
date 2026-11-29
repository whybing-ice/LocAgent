"""Evaluate report screening on real Daniş RSSI tracks with paired coordinate faults."""

import argparse
import csv
from dataclasses import dataclass, replace
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from locagent.agent.loc_agent import RangeReport, locate


CALIBRATION = [f"straight_{i:02}" for i in range(1, 6)]
TEST = [f"{shape}_{rotation}_rotation" for shape in ("rectangular", "zigzagging")
        for rotation in ("with", "without")]


@dataclass(frozen=True)
class Packet:
    time: float
    sensor: str
    rssi: float
    truth: tuple[float, float]


def read_track(folder, name, sensors):
    packets = []
    discarded = 0
    with (folder / f"{name}_all_sensors.mbd").open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            time, sensor, beacon, rssi, x, y = row[:6]
            if beacon != "e78f135624ce" or sensor not in sensors:
                raise ValueError(f"Unexpected device in {name}")
            if float(rssi) >= 0:
                discarded += 1
                continue
            packets.append(Packet(float(time), sensor, float(rssi), (float(x), float(y))))
    if not packets:
        raise ValueError(f"No usable packets in {name}")
    return sorted(packets, key=lambda p: p.time), discarded


def score(reports, now, truth, fault):
    baseline = locate(reports, now, long_window=15, delta=1)
    screened = locate(reports, now, long_window=15, delta=1, rejection_threshold=3)
    judged = [a for a in screened.assessments if a.status is not None]
    flagged = {a.anchor_id for a in judged if a.status in ("suspect_kept", "rejected")}
    return {
        "anchors": len(reports),
        "judged": len(judged),
        "fault_judged": int(any(a.anchor_id == fault for a in judged)),
        "fault_flagged": int(fault in flagged),
        "other_flagged": len(flagged - {fault}),
        "rejected": screened.rejected_anchor_id or "",
        "baseline_error": np.linalg.norm(np.subtract(baseline.position, truth))
            if baseline.position is not None else None,
        "screened_error": np.linalg.norm(np.subtract(screened.position, truth))
            if screened.position is not None else None,
    }


def main(folder, output):
    config = (folder / "tetam.dev").read_text(encoding="utf-8").splitlines()
    devices = json.loads(next(line.removeprefix("Dongles:") for line in config if line.startswith("Dongles:")))
    sensors = {key: tuple(value[0][:2]) for key, value in devices.items()}
    calibration = []
    discarded = 0
    for name in CALIBRATION:
        packets, skipped = read_track(folder, name, sensors)
        calibration.extend(packets)
        discarded += skipped
    distances = [np.linalg.norm(np.subtract(p.truth, sensors[p.sensor])) for p in calibration]
    slope, intercept = np.polyfit(np.log10(np.maximum(distances, 1)), [p.rssi for p in calibration], 1)
    if slope >= 0:
        raise ValueError("Calibration did not produce a decreasing range model")
    print(f"Calibration packets {len(calibration)}, excluded {discarded}, slope {slope:.3f}, intercept {intercept:.3f}")
    rng = np.random.default_rng(44)
    rows = []
    test_distances = []
    for name in TEST:
        packets, skipped = read_track(folder, name, sensors)
        test_distances.extend(np.linalg.norm(np.subtract(p.truth, sensors[p.sensor])) for p in packets)
        latest = {}
        for _, batch in groupby(packets, key=lambda p: int(p.time - packets[0].time)):
            for p in batch:
                distance = 10 ** ((p.rssi - intercept) / slope)
                latest[p.sensor] = RangeReport(p.time, p.sensor, sensors[p.sensor], distance)
            now = p.time
            reports = [r for r in latest.values() if now - r.timestamp <= 15]
            index = rng.integers(len(reports))
            angle = rng.uniform(0, 2 * np.pi)
            report = reports[index]
            offset = 10 * np.array([np.cos(angle), np.sin(angle)])
            corrupted = reports.copy()
            corrupted[index] = replace(report, position=tuple(np.add(report.position, offset)))
            for shift, observations, fault in [(0, reports, ""), (10, corrupted, report.anchor_id)]:
                metrics = score(observations, now, p.truth, fault)
                rows.append(dict(track=name, timestamp=now, shift_m=shift, fault=fault, **metrics))
        print(f"{name}: {len(packets)} packets, {skipped} excluded")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Test horizontal link range: {min(test_distances):.2f} to {max(test_distances):.2f} m")
    for shift in (0, 10):
        group = [r for r in rows if r["shift_m"] == shift]
        faults = sum(r["fault_judged"] for r in group)
        healthy = sum(r["judged"] for r in group) - faults
        print(f"Shift {shift} m, epochs {len(group)}, >=5 anchors {sum(r['anchors'] >= 5 for r in group)}, "
              f"fault flagged {sum(r['fault_flagged'] for r in group)}/{faults}, "
              f"other flagged {sum(r['other_flagged'] for r in group)}/{healthy}")
        rejected = [r for r in group if r["rejected"]]
        print(f"Correct removals {sum(r['rejected'] == r['fault'] for r in rejected)}/{len(rejected)} total removals")
        for method in ("baseline_error", "screened_error"):
            errors = [r[method] for r in group if r[method] is not None]
            if errors:
                print(f"{method}: solved {len(errors)}/{len(group)}, CEP90 {np.quantile(errors, 0.9):.3f} m")
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing tetam.dev and the nine merged MBD tracks")
    parser.add_argument("--log", type=Path, default=Path("results/tables/danis_filter.csv"))
    args = parser.parse_args()
    main(args.folder, args.log)
