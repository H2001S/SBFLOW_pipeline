import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from models.chunking import ChunkPlan
from models.document import DocumentStructureManifest


@dataclass
class PlanMetrics:
    trace_dir: str
    total_chunks: int
    total_blocks: int
    avg_tokens: float
    max_tokens: int
    over_limit_chunks: int
    empty_chunks: int
    heading_only_chunks: int
    table_chunks: int
    image_chunks: int
    avg_blocks_per_chunk: float
    repair_actions: list[str]
    split_precision: float | None = None
    split_recall: float | None = None
    split_f1: float | None = None
    keep_together_violations: int | None = None
    profile_match: bool | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate local chunk_plan traces and optionally compare them with a gold-set file."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=["run_traces"],
        help="Trace directories or a parent directory containing trace directories.",
    )
    parser.add_argument(
        "--gold-set",
        type=Path,
        default=None,
        help="Optional gold-set JSON file keyed by trace directory name or job_id.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of the readable text summary.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_chunk_plan(path: Path) -> ChunkPlan:
    payload = load_json(path)
    payload.setdefault("document_family", "unknown")
    payload.setdefault("primary_driver", payload.get("semantic_unit", "paragraph_group"))
    payload.setdefault("secondary_driver", None)
    payload.setdefault("fallback_driver", "paragraph_group")
    payload.setdefault("attach_rules_applied", [])
    payload.setdefault("observed_traits", [])
    payload.setdefault("profile_confidence", 0.0)
    payload.setdefault("repair_actions", [])
    return ChunkPlan.model_validate(payload)


def resolve_trace_dirs(raw_paths: list[str]) -> list[Path]:
    resolved: list[Path] = []
    for raw_path in raw_paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        if path.is_dir() and (path / "chunk_plan.json").exists():
            resolved.append(path)
            continue
        if path.is_dir():
            resolved.extend(
                sorted(
                    child
                    for child in path.iterdir()
                    if child.is_dir() and (child / "chunk_plan.json").exists()
                )
            )
            continue
        raise FileNotFoundError(f"Trace directory not found or missing chunk_plan.json: {path}")
    return resolved


def evaluate_trace_dir(trace_dir: Path, gold_entry: dict[str, Any] | None) -> PlanMetrics:
    plan = load_chunk_plan(trace_dir / "chunk_plan.json")
    manifest = DocumentStructureManifest.model_validate(load_json(trace_dir / "document_structure.json"))
    heading_block_ids = {heading.block_id for heading in manifest.headings}
    chunk_split_after = {
        chunk.block_ids[-1]
        for chunk in plan.chunks[:-1]
        if chunk.block_ids
    }

    metrics = PlanMetrics(
        trace_dir=trace_dir.name,
        total_chunks=plan.total_chunks,
        total_blocks=plan.total_blocks,
        avg_tokens=(
            round(sum(chunk.estimated_tokens for chunk in plan.chunks) / plan.total_chunks, 2)
            if plan.total_chunks
            else 0.0
        ),
        max_tokens=max((chunk.estimated_tokens for chunk in plan.chunks), default=0),
        over_limit_chunks=sum(1 for chunk in plan.chunks if chunk.exceeds_max_tokens),
        empty_chunks=sum(1 for chunk in plan.chunks if chunk.block_count == 0 or chunk.char_count == 0 and not (chunk.has_tables or chunk.has_images)),
        heading_only_chunks=sum(
            1 for chunk in plan.chunks if chunk.block_ids and set(chunk.block_ids).issubset(heading_block_ids)
        ),
        table_chunks=sum(1 for chunk in plan.chunks if chunk.has_tables),
        image_chunks=sum(1 for chunk in plan.chunks if chunk.has_images),
        avg_blocks_per_chunk=(
            round(sum(chunk.block_count for chunk in plan.chunks) / plan.total_chunks, 2)
            if plan.total_chunks
            else 0.0
        ),
        repair_actions=plan.repair_actions,
    )

    if gold_entry is None:
        return metrics

    expected_profile = gold_entry.get("expected_profile") or {}
    if expected_profile:
        metrics.profile_match = (
            expected_profile.get("document_family", plan.document_family) == plan.document_family
            and expected_profile.get("primary_driver", plan.primary_driver) == plan.primary_driver
            and expected_profile.get("secondary_driver", plan.secondary_driver) == plan.secondary_driver
        )

    expected_splits = {
        block_id
        for block_id in gold_entry.get("expected_split_after_block_ids", [])
        if isinstance(block_id, str) and block_id.strip()
    }
    if expected_splits:
        true_positives = len(chunk_split_after & expected_splits)
        precision = true_positives / len(chunk_split_after) if chunk_split_after else 0.0
        recall = true_positives / len(expected_splits) if expected_splits else 0.0
        if precision + recall:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        metrics.split_precision = round(precision, 3)
        metrics.split_recall = round(recall, 3)
        metrics.split_f1 = round(f1, 3)

    keep_sets = [
        [block_id for block_id in group if isinstance(block_id, str) and block_id.strip()]
        for group in gold_entry.get("must_keep_together", [])
        if isinstance(group, list)
    ]
    if keep_sets:
        violations = 0
        for group in keep_sets:
            if not group:
                continue
            containing_chunks = {
                chunk.chunk_id
                for chunk in plan.chunks
                if any(block_id in chunk.block_ids for block_id in group)
            }
            if len(containing_chunks) > 1:
                violations += 1
        metrics.keep_together_violations = violations

    return metrics


def load_gold_entries(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Gold-set file must be a JSON object keyed by trace directory name or job_id")
    return {
        key: value
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, dict)
    }


def print_human(metrics: list[PlanMetrics]) -> None:
    for item in metrics:
        print(f"\n=== {item.trace_dir} ===")
        print(
            "chunks={chunks} blocks={blocks} avg_tokens={avg_tokens} max_tokens={max_tokens} "
            "over_limit={over_limit} heading_only={heading_only} empty={empty}".format(
                chunks=item.total_chunks,
                blocks=item.total_blocks,
                avg_tokens=item.avg_tokens,
                max_tokens=item.max_tokens,
                over_limit=item.over_limit_chunks,
                heading_only=item.heading_only_chunks,
                empty=item.empty_chunks,
            )
        )
        print(
            "table_chunks={table_chunks} image_chunks={image_chunks} avg_blocks_per_chunk={avg_blocks}".format(
                table_chunks=item.table_chunks,
                image_chunks=item.image_chunks,
                avg_blocks=item.avg_blocks_per_chunk,
            )
        )
        if item.profile_match is not None:
            print(f"profile_match={item.profile_match}")
        if item.split_f1 is not None:
            print(
                f"split_precision={item.split_precision} split_recall={item.split_recall} split_f1={item.split_f1}"
            )
        if item.keep_together_violations is not None:
            print(f"keep_together_violations={item.keep_together_violations}")
        if item.repair_actions:
            print("repair_actions=" + ", ".join(item.repair_actions))


def main() -> None:
    args = parse_args()
    trace_dirs = resolve_trace_dirs(args.paths)
    gold_entries = load_gold_entries(args.gold_set)
    metrics = [
        evaluate_trace_dir(trace_dir, gold_entries.get(trace_dir.name))
        for trace_dir in trace_dirs
    ]

    if args.json:
        print(json.dumps([asdict(item) for item in metrics], indent=2, ensure_ascii=False))
        return
    print_human(metrics)


if __name__ == "__main__":
    main()
