"""Route-based FIFO queue evaluator with finite storage for the BO4Mob networks."""

from __future__ import annotations

import csv
import json
import math
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
REPO = ROOT / "third_party" / "BO4Mob-main"
DT_SECONDS = 10
CAPACITY_PER_LANE_VPH = 1500.0
JAM_SPACING_METERS = 5.0


@dataclass(frozen=True)
class NetworkModel:
    network: str
    paths: tuple[tuple[int, ...], ...]
    edge_ids: tuple[str, ...]
    free_flow_steps: np.ndarray
    capacity_per_step: np.ndarray
    storage_vehicles: np.ndarray
    sensor_indices: np.ndarray
    target_counts: np.ndarray
    od_end_time: int
    sensor_start_time: int
    sensor_end_time: int
    sim_end_time: int


def load_model(network: str, capacity_vph: float | None = None,
               jam_spacing_m: float | None = None, storage_blocking: bool = True) -> NetworkModel:
    """Load a route-based LF model with optional global capacity/storage settings."""
    capacity_setting = CAPACITY_PER_LANE_VPH if capacity_vph is None else float(capacity_vph)
    spacing_setting = JAM_SPACING_METERS if jam_spacing_m is None else float(jam_spacing_m)
    config = json.loads((REPO / "config" / f"sim_setup_network_{network}.json").read_text())
    net_path = REPO / "network" / f"network_{network}" / "net.xml"
    route_path = REPO / "network" / f"network_{network}" / "routes_single.csv"
    od_path = REPO / "od_for_single_run" / f"od_{network}.csv"
    target_path = REPO / "sensor_data" / "221014" / f"gt_edge_data_{network}_221014_08-09.csv"

    edge_ids: list[str] = []
    delays: list[int] = []
    capacities: list[float] = []
    storage: list[float] = []
    for _, element in ET.iterparse(net_path, events=("end",)):
        if element.tag != "edge" or element.get("function") == "internal":
            continue
        lanes = element.findall("lane")
        if not lanes:
            continue
        speed = float(lanes[0].get("speed", "0"))
        length = float(lanes[0].get("length", "0"))
        if speed <= 0 or length <= 0:
            raise ValueError(f"Invalid speed or length on edge {element.get('id')}")
        edge_ids.append(element.attrib["id"])
        delays.append(max(1, math.ceil(length / speed / DT_SECONDS)))
        capacities.append(len(lanes) * capacity_setting * DT_SECONDS / 3600.0)
        storage_limit = max(len(lanes) * length / spacing_setting, capacities[-1])
        storage.append(storage_limit if storage_blocking else math.inf)
        element.clear()
    edge_index = {name: i for i, name in enumerate(edge_ids)}

    with route_path.open(newline="", encoding="utf-8-sig") as file:
        route_map = {
            (row["fromTaz"], row["toTaz"]): tuple(edge_index[e] for e in row["route_edges"].split())
            for row in csv.DictReader(file)
        }
    with od_path.open(newline="", encoding="utf-8-sig") as file:
        paths = tuple(route_map[(row["fromTaz"], row["toTaz"])] for row in csv.DictReader(file))
    with target_path.open(newline="", encoding="utf-8-sig") as file:
        sensors = list(csv.DictReader(file))
    sensor_indices = np.asarray([edge_index[row["link_id"]] for row in sensors], dtype=int)
    targets = np.asarray([float(row["interval_nVehContrib"]) for row in sensors])
    return NetworkModel(
        network=network,
        paths=paths,
        edge_ids=tuple(edge_ids),
        free_flow_steps=np.asarray(delays, dtype=int),
        capacity_per_step=np.asarray(capacities),
        storage_vehicles=np.asarray(storage),
        sensor_indices=sensor_indices,
        target_counts=targets,
        od_end_time=int(config["od_end_time"]),
        sensor_start_time=int(config["sensor_start_time"]),
        sensor_end_time=int(config["sensor_end_time"]),
        sim_end_time=int(config["sim_end_time"]),
    )


def predict_counts_storage(model: NetworkModel, x: np.ndarray) -> np.ndarray:
    """Point queues with finite link storage and shared entry/discharge limits."""
    x = np.asarray(x, dtype=float)
    if len(x) != len(model.paths) or np.any(x < 0):
        raise ValueError("Invalid OD vector")
    n_steps = model.sim_end_time // DT_SECONDS
    n_departure_steps = model.od_end_time // DT_SECONDS
    scheduled: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_steps + 1)]
    exit_queues: list[deque[list[float]]] = [deque() for _ in model.edge_ids]
    source_queues: list[deque[list[float]]] = [deque() for _ in model.edge_ids]
    active_exits: set[int] = set()
    active_sources: set[int] = set()
    occupancy = np.zeros(len(model.edge_ids))
    counts = np.zeros(len(model.edge_ids))
    amount_per_step = np.round(x, 1) / n_departure_steps
    start_bin = model.sensor_start_time // DT_SECONDS
    end_bin = model.sensor_end_time // DT_SECONDS

    for step in range(n_steps + 1):
        for edge, route_index, position, amount in scheduled[step]:
            exit_queues[edge].append([route_index, position, amount])
            active_exits.add(edge)
        received = np.zeros(len(model.edge_ids))
        for edge in sorted(active_exits):
            remaining = float(model.capacity_per_step[edge])
            queue = exit_queues[edge]
            while queue and remaining > 1e-12:
                packet = queue[0]
                route_index = int(packet[0])
                position = int(packet[1])
                path = model.paths[route_index]
                next_position = position + 1
                next_edge = path[next_position] if next_position < len(path) else None
                if next_edge is not None:
                    available = min(
                        model.storage_vehicles[next_edge] - occupancy[next_edge],
                        model.capacity_per_step[next_edge] - received[next_edge],
                    )
                    if available <= 1e-12:
                        break
                    amount = min(packet[2], remaining, available)
                else:
                    amount = min(packet[2], remaining)
                packet[2] -= amount
                remaining -= amount
                occupancy[edge] -= amount
                if start_bin <= step < end_bin:
                    counts[edge] += amount
                if next_edge is not None:
                    occupancy[next_edge] += amount
                    received[next_edge] += amount
                    arrival_step = step + int(model.free_flow_steps[next_edge])
                    if arrival_step <= n_steps:
                        scheduled[arrival_step].append((next_edge, route_index, next_position, amount))
                if packet[2] <= 1e-12:
                    queue.popleft()
            if not queue:
                active_exits.discard(edge)

        if step < n_departure_steps:
            for route_index, path in enumerate(model.paths):
                amount = float(amount_per_step[route_index])
                if amount > 0:
                    first = path[0]
                    source_queues[first].append([route_index, amount])
                    active_sources.add(first)
        for edge in sorted(active_sources):
            available = min(
                model.storage_vehicles[edge] - occupancy[edge],
                model.capacity_per_step[edge] - received[edge],
            )
            queue = source_queues[edge]
            while queue and available > 1e-12:
                packet = queue[0]
                amount = min(packet[1], available)
                packet[1] -= amount
                available -= amount
                occupancy[edge] += amount
                received[edge] += amount
                arrival_step = step + int(model.free_flow_steps[edge])
                if arrival_step <= n_steps:
                    scheduled[arrival_step].append((edge, int(packet[0]), 0, amount))
                if packet[1] <= 1e-12:
                    queue.popleft()
            if not queue:
                active_sources.discard(edge)
        if np.any(occupancy < -1e-8) or np.any(occupancy > model.storage_vehicles + 1e-8):
            raise AssertionError("Link storage conservation failed")
    return counts[model.sensor_indices]


def evaluate_storage(model: NetworkModel, x: np.ndarray) -> dict:
    start = time.perf_counter()
    counts = predict_counts_storage(model, x)
    target = model.target_counts
    return {
        "lf_nrmse": float(np.sqrt(np.mean((counts - target) ** 2)) / np.mean(target)),
        "lf_sensor_counts": counts.tolist(),
        "lf_seconds": time.perf_counter() - start,
    }
