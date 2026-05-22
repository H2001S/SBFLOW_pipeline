import asyncio
import base64
import logging
from copy import deepcopy

from models.chunking import AssembledChunk
from models.extraction import ExtractedImage
from services.claude import describe_image
from utils.config import get_settings
from utils.supabase import get_supabase_client

logger = logging.getLogger(__name__)


async def enrich_chunks_with_image_descriptions(
    *,
    chunks: list[AssembledChunk],
    images: list[ExtractedImage],
) -> list[AssembledChunk]:
    settings = get_settings()

    if not settings.vision_enabled:
        return chunks

    all_paths: set[str] = set()
    for chunk in chunks:
        all_paths.update(chunk.image_storage_paths)

    if not all_paths:
        return chunks

    image_by_path: dict[str, ExtractedImage] = {
        img.storage_path: img for img in images if img.storage_path in all_paths
    }

    path_to_context: dict[str, str] = {}
    for chunk in chunks:
        for path in chunk.image_storage_paths:
            if path not in path_to_context:
                path_to_context[path] = chunk.text

    descriptions: dict[str, str] = {}
    decorative_paths: set[str] = set()
    semaphore = asyncio.Semaphore(settings.vision_max_concurrency)

    async def process_image(storage_path: str) -> None:
        async with semaphore:
            try:
                image_bytes = await asyncio.to_thread(
                    _download_image, storage_path
                )
            except Exception:
                logger.warning("Failed to download image %s, skipping", storage_path)
                return

            if len(image_bytes) < settings.vision_min_image_bytes:
                decorative_paths.add(storage_path)
                img = image_by_path.get(storage_path)
                if img is not None:
                    img.is_decorative = True
                return

            img = image_by_path.get(storage_path)
            media_type = (img.mime_type if img and img.mime_type else None) or _guess_media_type(storage_path)
            encoded = base64.b64encode(image_bytes).decode("ascii")
            context = path_to_context.get(storage_path, "")

            try:
                result = await describe_image(
                    image_base64=encoded,
                    media_type=media_type,
                    chunk_context=context,
                )
            except Exception:
                logger.warning("Vision API failed for image %s, skipping", storage_path)
                return

            if img is not None:
                img.description = result.description
                img.is_decorative = result.is_decorative

            if result.is_decorative:
                decorative_paths.add(storage_path)
            else:
                descriptions[storage_path] = result.description

    await asyncio.gather(*(process_image(path) for path in sorted(all_paths)))

    enriched: list[AssembledChunk] = []
    for chunk in chunks:
        chunk_descriptions: dict[str, str] = {}
        annotations: list[str] = []

        for path in chunk.image_storage_paths:
            if path in descriptions:
                chunk_descriptions[path] = descriptions[path]
                annotations.append(f"[Image: {descriptions[path]}]")

        if annotations:
            new_text = chunk.text + "\n\n" + "\n\n".join(annotations)
            enriched.append(chunk.model_copy(update={
                "text": new_text,
                "char_count": len(new_text),
                "image_descriptions": chunk_descriptions,
                "vision_enriched": True,
            }))
        else:
            enriched.append(chunk)

    return enriched


def _download_image(storage_path: str) -> bytes:
    client = get_supabase_client()
    settings = get_settings()
    return client.storage.from_(settings.supabase_storage_bucket).download(storage_path)


def _guess_media_type(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".jpg") or lower.endswith(".jpeg"):
        return "image/jpeg"
    if lower.endswith(".gif"):
        return "image/gif"
    if lower.endswith(".webp"):
        return "image/webp"
    return "image/png"
