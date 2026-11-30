-- Expiry for facts and tasks, so nothing derived from Google passes the 30-day hold Google puts on what comes out of
-- its APIs. On 2026-11-26 the owner's Workspace report found the hole: signals and raw content already carry
-- expires_at, but facts and tasks never did, so 63 derived facts and 59 tasks had no date at which they stop existing.
-- Facts the owner stated themselves are the exception and are never expired by this backfill: their origin is
-- "owner" in provenance_json, and they stay until the owner removes them.
ALTER TABLE facts ADD COLUMN expires_at TEXT;
ALTER TABLE tasks ADD COLUMN expires_at TEXT;

-- Only rows with a date are indexed: prune_expired looks for expires_at<=now and nothing else, so the rows that never
-- expire cost nothing to keep.
CREATE INDEX IF NOT EXISTS idx_facts_expiry
 ON facts(profile_key, owner_id, expires_at) WHERE expires_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_tasks_expiry
 ON tasks(profile_key, owner_id, expires_at) WHERE expires_at IS NOT NULL;

-- One hold of 30 days for what the agent inferred, counted from the day this migration runs: the derived facts are
-- already in the database, so their own created_at is not the reference Google's limit is about.
UPDATE facts
   SET expires_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '+30 days')
 WHERE expires_at IS NULL
   AND COALESCE(json_extract(provenance_json, '$.origin'), '') != 'owner';

-- A task is the owner's own paperwork, not Google's data, so it gets an idle hold of 90 days and only once it is
-- closed: an open task is still being worked on and must not vanish under the owner.
UPDATE tasks
   SET expires_at = strftime('%Y-%m-%dT%H:%M:%SZ', COALESCE(updated_at, created_at), '+90 days')
 WHERE expires_at IS NULL
   AND status IN ('done', 'abandoned', 'expired');
