-- Add name and content_hash columns to documents table.
-- name: human-readable display name derived from the original filename.
-- content_hash: SHA-256 hex digest of the uploaded file bytes for duplicate detection.

ALTER TABLE public.documents
    ADD COLUMN IF NOT EXISTS name text,
    ADD COLUMN IF NOT EXISTS content_hash text;

-- Index for fast duplicate lookups within a client+copilot scope.
CREATE INDEX IF NOT EXISTS idx_documents_content_hash
    ON public.documents (client_id, copilot_id, content_hash)
    WHERE content_hash IS NOT NULL;
