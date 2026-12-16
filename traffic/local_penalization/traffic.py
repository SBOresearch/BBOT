"""Evaluate the archived BO4Mob SUMO calibration objectives."""
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent / "third_party/BO4Mob-main"
sys.path.insert(0, str(REPO / "src"))
from simulation.sumo_runner import update_trip_routes

SIM_SEED = 0
# dimension, initial evaluations, per-fidelity cap
CASES = {
    "2corridor": (21, 20, 320),
    "3junction": (44, 30, 830),
}


def command(args, directory=None):
    args = [str(arg) for arg in args]
    result = subprocess.run(args, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding="utf-8", errors="replace", timeout=600)
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name} exited {result.returncode}\n{result.stderr[-4000:]}"
                           f"\n{result.stdout[-1000:]}")
    return result.stdout


def find_sumo(bin_dir=None):
    tools = []
    for name in ("sumo", "od2trips"):
        path = shutil.which(name, path=str(bin_dir) if bin_dir is not None else None)
        if path is None:
            raise RuntimeError(f"Missing {name}. Add SUMO 1.12.0 to PATH or specify --sumo-bin.")
        tools.append(str(Path(path).resolve()))
    versions = [command([exe, "--version"]).splitlines()[0] for exe in tools]
    if any("Version 1.12.0" not in version for version in versions):
        raise RuntimeError(f"Use SUMO and od2trips 1.12.0 for the BO4Mob protocol: {versions}")
    return tuple(tools), versions


@dataclass(frozen=True)
class Evaluation:
    value: float
    seconds: float
    counts: list


class Traffic:
    def __init__(self, case, tools, scratch):
        self.case = case
        self.dim, self.initial, self.cap = CASES[case]
        paths = REPO / "network" / f"network_{case}"
        self.config = json.loads((REPO / "config" / f"sim_setup_network_{case}.json").read_text())
        self.lower, self.upper = (self.config[name] for name in ("od_bound_start", "od_bound_end"))
        self.routes = pd.read_csv(paths / "routes_single.csv", index_col=0, dtype=str)
        self.od = [(n.get("from"), n.get("to")) for n in ET.parse(paths / "od.xml").iter("tazRelation")]
        csv_od = pd.read_csv(REPO / "od_for_single_run" / f"od_{case}.csv", dtype=str)
        if len(self.od) != self.dim or self.od != list(zip(csv_od.fromTaz, csv_od.toTaz)):
            raise ValueError(f"Unexpected OD ordering for {case}")
        target_file = REPO / "sensor_data" / "221014" / f"gt_edge_data_{case}_221014_08-09.csv"
        with target_file.open(encoding="utf-8-sig", newline="") as file:
            sensors = list(csv.DictReader(file))
        self.links = [row["link_id"] for row in sensors]
        self.targets = np.array([float(row["interval_nVehContrib"]) for row in sensors])
        self.target_indices = {edge: i for i, edge in enumerate(self.links)}
        if len(self.links) != len(self.target_indices) or self.targets.mean() <= 0:
            raise ValueError(f"Invalid detector targets for {case}")
        self.net = paths / "net.xml"
        self.taz = paths / "taz.xml"
        self.additional = paths / "additional.xml"
        self.sumo, self.od2trips = tools
        self.scratch = scratch

    def key(self, point):
        return tuple(np.round(self.lower + (self.upper - self.lower) * np.asarray(point), 1))

    def high(self, point):
        began = perf_counter()
        with TemporaryDirectory(prefix=f"{self.case}_", dir=self.scratch) as tmp:
            here = Path(tmp)
            data = ET.Element("data")
            interval = ET.SubElement(data, "interval", id="DEFAULT_VEHTYPE", begin="0",
                                     end=str(self.config["od_end_time"]))
            for (start, end), count in zip(self.od, self.key(point)):
                ET.SubElement(interval, "tazRelation", {"from": start, "to": end, "count": str(count)})
            ET.ElementTree(data).write(here / "od.xml", encoding="utf-8", xml_declaration=True)
            command([self.od2trips, "--spread.uniform", "--taz-files", self.taz, "--tazrelation-files", "od.xml",
                     "-o", "original_trips.xml"], here)
            update_trip_routes(here / "original_trips.xml", here / "trips.xml", self.routes.copy(), "single")
            additional = ET.parse(self.additional)
            for edge_data in additional.iter("edgeData"):
                edge_data.set("file", "edge_data.xml")
            additional.write(here / "additional.xml", encoding="utf-8", xml_declaration=True)
            command([self.sumo, "--ignore-route-errors", "true", "--net-file", self.net,
                     "--routes", "trips.xml", "-b", self.config["sim_start_time"], "-e", self.config["sim_end_time"],
                     "--additional-files", "additional.xml", "--duration-log.statistics", "--xml-validation", "never",
                     "--no-warnings", "--mesosim", "true", "--seed", SIM_SEED],
                    here)
            counts = self.read_counts(here / "edge_data.xml")
        value = float(np.sqrt(np.mean((counts - self.targets) ** 2)) / np.mean(self.targets))
        return Evaluation(value, perf_counter() - began, counts.tolist())

    def read_counts(self, path):
        counts = np.zeros_like(self.targets)
        start = self.config["sensor_start_time"]
        end = self.config["sensor_end_time"]
        for interval in ET.parse(path).getroot().findall("interval"):
            if float(interval.attrib["begin"]) < start or float(interval.attrib["end"]) > end:
                continue
            for edge in interval.findall("edge"):
                i = self.target_indices.get(edge.attrib["id"])
                if i is not None:
                    counts[i] += float(edge.get("arrived", 0)) + float(edge.get("left", 0))
        return counts
