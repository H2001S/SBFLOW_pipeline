from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from models.document import DocumentStructureManifest


class DetectedFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    XLSX = "xlsx"
    URL = "url"
    IMAGE_ONLY = "image_only"
    UNSUPPORTED = "unsupported"


class BoundingBox(BaseModel):
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None


class FormatDetectionResult(BaseModel):
    detected_format: DetectedFormat
    mime_type: str
    description: str
    detected_url: str | None = None


class ExtractedImage(BaseModel):
    page_number: int
    bounding_box: BoundingBox | None = None
    storage_path: str
    signed_url: str | None = None
    mime_type: str | None = None
    image_relative_path: str | None = None
    description: str | None = None
    is_decorative: bool | None = None


class ExtractedPage(BaseModel):
    page_number: int
    text: str
    markdown: str | None = None
    char_count: int
    has_tables: bool = False
    has_images: bool = False


class ExtractionQualityMetrics(BaseModel):
    avg_chars_per_page: float
    garbled_char_ratio: float
    has_tables_detected: bool
    has_images_detected: bool
    table_integrity_score: float


class ExtractionQualityResult(BaseModel):
    quality_score: int
    metrics: ExtractionQualityMetrics


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    detected_format: DetectedFormat
    mime_type: str
    parser: str
    pages: list[ExtractedPage]
    structured_text: str
    images: list[ExtractedImage]
    quality: ExtractionQualityResult
    warnings: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    source_url: str | None = None
    structure_manifest: DocumentStructureManifest | None = Field(default=None, exclude=True)
