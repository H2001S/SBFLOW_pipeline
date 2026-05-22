import argparse
import asyncio
import json
from pathlib import Path

from models.document import decide_relevance
from models.extraction import ExtractionResult
from models.goal import GoalInput, PrimaryUseCase, Priority, UserRole
from services.claude import analyze_document, generate_document_summary
from utils.config import get_settings


DEFAULT_SAMPLES = [
    "516c088f-6512-44ed-8463-89e8436b00d4.extraction_result.json",
    "8da5d044-c89d-45aa-ac67-77f37eb1d49e.extraction_result.json",
    "c9acb760-29ed-4161-9eeb-1cf1ffaa2cd2.extraction_result.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Claude document summary and strategy analysis against local extraction examples."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=DEFAULT_SAMPLES,
        help="Paths to extraction_result JSON files. Defaults to the three bundled examples.",
    )
    parser.add_argument("--user-role", default=UserRole.RECRUITER.value, choices=[item.value for item in UserRole])
    parser.add_argument(
        "--primary-use-case",
        default=PrimaryUseCase.CANDIDATE_SCREENING.value,
        choices=[item.value for item in PrimaryUseCase],
    )
    parser.add_argument("--priority", default=Priority.QUALITY.value, choices=[item.value for item in Priority])
    parser.add_argument("--extra-context", default=None)
    return parser.parse_args()


def load_extraction_result(path: Path) -> ExtractionResult:
    payload = json.loads(path.read_text(encoding="utf-8"))
    extraction_payload = payload.get("extraction_result") if isinstance(payload, dict) else None
    if extraction_payload is None:
        extraction_payload = payload
    return ExtractionResult.model_validate(extraction_payload)


async def evaluate_path(path: Path, goal_input: GoalInput) -> None:
    extraction = load_extraction_result(path)
    summary = await generate_document_summary(
        file_name=path.name,
        detected_format=extraction.detected_format,
        extraction=extraction,
    )
    strategy = await analyze_document(
        file_name=path.name,
        goal_input=goal_input,
        detected_format=extraction.detected_format,
        extraction=extraction,
        summary=summary,
    )
    settings = get_settings()
    decision = decide_relevance(
        strategy.relevance_score,
        proceed_threshold=float(settings.document_relevance_proceed_threshold),
        warn_threshold=float(settings.document_relevance_warn_threshold),
    )

    print(f"\n=== {path.name} ===")
    print(f"format={extraction.detected_format.value} parser={extraction.parser} pages={len(extraction.pages)}")
    print(f"summary={summary}")
    print("strategy=")
    print(json.dumps(strategy.model_dump(mode="json"), indent=2, ensure_ascii=False))
    print(f"gate={decision.value}")


async def main() -> None:
    args = parse_args()
    goal_input = GoalInput(
        user_role=UserRole(args.user_role),
        primary_use_case=PrimaryUseCase(args.primary_use_case),
        priority=Priority(args.priority),
        extra_context=args.extra_context,
    )
    for raw_path in args.paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        await evaluate_path(path, goal_input)


if __name__ == "__main__":
    asyncio.run(main())
