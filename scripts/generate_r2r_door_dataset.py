#!/usr/bin/env python3
"""Generate door-navigation samples from R2R trajectories.

This script is a lightweight data-generation framework for the pipeline:

    R2R json + rendered Matterport images + door detections
        -> (image, door_bbox, future viewpoint sequence) training json

It intentionally keeps rendering and detection as pluggable steps. In a full
setup you can either:
  1. render images with MatterSim before running this script, then pass an
     image path template; and
  2. run a door detector before this script and pass its detection json.

The generated samples follow the baseline described in the project notes:
every detected door at a trajectory viewpoint becomes one training example
whose target path is the remaining future viewpoints in that R2R path.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


BBox = list[float]


@dataclass(frozen=True)
class DoorSample:
    """One training example for image+door-box -> future viewpoint sequence."""

    scan: str
    viewpoint: str
    image: str
    door_bbox: BBox
    path: list[str]
    instruction_id: str | None = None
    door_score: float | None = None


def load_json(path: Path) -> Any:
    """Load a JSON file with a helpful path in errors."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_r2r_items(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load and concatenate one or more R2R json files.

    R2R split files are normally lists of trajectory items. Each item contains
    at least a `scan` id and a `path` list of viewpoint ids.
    """
    items: list[dict[str, Any]] = []
    for path in paths:
        data = load_json(path)
        if not isinstance(data, list):
            raise ValueError(f"R2R file must contain a list: {path}")
        items.extend(data)
    return items


def normalize_bbox(raw_bbox: Any) -> BBox:
    """Validate and normalize a detector bbox to [x1, y1, x2, y2]."""
    if not isinstance(raw_bbox, list | tuple) or len(raw_bbox) != 4:
        raise ValueError(f"door bbox must be a 4-element list, got: {raw_bbox!r}")
    return [float(v) for v in raw_bbox]


def detection_key(scan: str, viewpoint: str) -> str:
    """Canonical key used for joining detections with R2R viewpoints."""
    return f"{scan}:{viewpoint}"


def load_door_detections(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load door detections and index them by `scan:viewpoint`.

    Supported input formats:

    1. List format:
       [
         {"scan": "scan1", "viewpoint": "vp1", "door_bbox": [x1,y1,x2,y2]},
         {"scan": "scan1", "viewpoint": "vp2", "doors": [
           {"bbox": [x1,y1,x2,y2], "score": 0.9}
         ]}
       ]

    2. Dict format:
       {
         "scan1:vp1": [{"bbox": [x1,y1,x2,y2], "score": 0.9}],
         "scan1:vp2": [[x1,y1,x2,y2]]
       }
    """
    data = load_json(path)
    indexed: dict[str, list[dict[str, Any]]] = {}

    if isinstance(data, dict):
        for key, detections in data.items():
            if isinstance(detections, dict):
                detections = [detections]
            indexed[key] = [_normalize_detection(d) for d in detections]
        return indexed

    if not isinstance(data, list):
        raise ValueError("Door detections must be either a list or a dict")

    for record in data:
        if not isinstance(record, dict):
            raise ValueError(f"Detection record must be a dict, got: {record!r}")
        scan = record.get("scan")
        viewpoint = record.get("viewpoint")
        if not scan or not viewpoint:
            raise ValueError(f"Detection record needs scan and viewpoint: {record!r}")

        raw_doors = record.get("doors")
        if raw_doors is None:
            raw_bbox = record.get("door_bbox") or record.get("bbox")
            if raw_bbox is None:
                continue
            raw_doors = [{"bbox": raw_bbox, "score": record.get("score")}]
        elif _looks_like_bbox(raw_doors):
            raw_doors = [{"bbox": raw_doors, "score": record.get("score")}]

        key = detection_key(str(scan), str(viewpoint))
        indexed.setdefault(key, []).extend(_normalize_detection(d) for d in raw_doors)

    return indexed


def _looks_like_bbox(value: Any) -> bool:
    return isinstance(value, list | tuple) and len(value) == 4 and all(
        isinstance(v, int | float) for v in value
    )


def _normalize_detection(raw_detection: Any) -> dict[str, Any]:
    if _looks_like_bbox(raw_detection):
        return {"bbox": normalize_bbox(raw_detection), "score": None}
    if not isinstance(raw_detection, dict):
        raise ValueError(f"Door detection must be a bbox or dict, got: {raw_detection!r}")
    bbox = raw_detection.get("bbox") or raw_detection.get("door_bbox")
    return {
        "bbox": normalize_bbox(bbox),
        "score": raw_detection.get("score"),
    }


def image_path_from_template(template: str, scan: str, viewpoint: str) -> str:
    """Expand an image path template.

    Example template: `images/{scan}_{viewpoint}.jpg`.
    """
    return template.format(scan=scan, viewpoint=viewpoint)


def build_samples(
    r2r_items: Iterable[dict[str, Any]],
    detections_by_viewpoint: dict[str, list[dict[str, Any]]],
    image_template: str,
    *,
    min_future_steps: int = 1,
) -> list[DoorSample]:
    """Create baseline samples from R2R paths and detected doors.

    For each trajectory item with path A->B->C->D, a detected door at B creates
    a sample whose target `path` is [C, D]. Viewpoints without enough future
    steps are skipped.
    """
    samples: list[DoorSample] = []
    for item in r2r_items:
        scan = str(item["scan"])
        path = [str(vp) for vp in item["path"]]
        instruction_id = str(item.get("instr_id") or item.get("path_id") or "") or None

        for index, viewpoint in enumerate(path):
            future_path = path[index + 1 :]
            if len(future_path) < min_future_steps:
                continue

            key = detection_key(scan, viewpoint)
            for door in detections_by_viewpoint.get(key, []):
                samples.append(
                    DoorSample(
                        scan=scan,
                        viewpoint=viewpoint,
                        image=image_path_from_template(image_template, scan, viewpoint),
                        door_bbox=door["bbox"],
                        path=future_path,
                        instruction_id=instruction_id,
                        door_score=door.get("score"),
                    )
                )
    return samples


def save_samples(samples: Iterable[DoorSample], output_path: Path) -> None:
    """Write samples as pretty JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(sample) for sample in samples]
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate (image, door bbox) -> future viewpoint sequence samples from R2R."
    )
    parser.add_argument(
        "--r2r-json",
        type=Path,
        nargs="+",
        required=True,
        help="One or more R2R split json files, e.g. R2R_train.json.",
    )
    parser.add_argument(
        "--door-detections",
        type=Path,
        required=True,
        help="JSON door detections keyed by scan/viewpoint or stored as records.",
    )
    parser.add_argument(
        "--image-template",
        default="images/{scan}_{viewpoint}.jpg",
        help="Rendered RGB image path template. Available fields: {scan}, {viewpoint}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output training dataset json path.",
    )
    parser.add_argument(
        "--min-future-steps",
        type=int,
        default=1,
        help="Skip samples with fewer than this many target viewpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    r2r_items = load_r2r_items(args.r2r_json)
    detections = load_door_detections(args.door_detections)
    samples = build_samples(
        r2r_items,
        detections,
        args.image_template,
        min_future_steps=args.min_future_steps,
    )
    save_samples(samples, args.output)
    print(f"Wrote {len(samples)} samples to {args.output}")


if __name__ == "__main__":
    main()
