-- Add structural classification and primary intent fields to chunks table.
-- These are populated by the chunk enrichment step (contextual prefix generation).
-- Existing rows get safe defaults: false for booleans, 'other' for primary_intent.

ALTER TABLE chunks
  ADD COLUMN IF NOT EXISTS has_procedure boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS has_warning boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS has_specification boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS primary_intent text NOT NULL DEFAULT 'other';

-- Index for filtered retrieval by intent type
CREATE INDEX IF NOT EXISTS idx_chunks_primary_intent ON chunks (primary_intent);

-- Composite index for common filter combinations on document-level queries
CREATE INDEX IF NOT EXISTS idx_chunks_document_intent ON chunks (document_id, primary_intent);
