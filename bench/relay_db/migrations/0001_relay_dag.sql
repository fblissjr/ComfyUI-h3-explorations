-- SQLite-backed content-addressed DAG for 3-pass cross-modal AV relay (`data/relay.sqlite`, never in git).
-- Rules:
--   * Every table is STRICT with typed columns; ordered lists live in child tables with `ord`.
--   * Zero JSON columns; no tool calls SQLite JSON functions.
--   * Files are named by `(root, relpath)` in `location` and by bytes (`sha256`) in `artifact`.
--   * A location is written once (`location_is_written_once`); new runs write new run-ID paths.
--   * Prompts, seed overrides, and runs are append-only; "what stands" is exposed via views.

-- places and bytes ----------------------------------------------------------------------------------------------------
CREATE TABLE root (
  name TEXT PRIMARY KEY,
  what TEXT NOT NULL
) STRICT;

CREATE TABLE artifact (
  id INTEGER PRIMARY KEY,
  sha256 TEXT NOT NULL UNIQUE CHECK (length(sha256) = 64),
  bytes INTEGER NOT NULL CHECK (bytes >= 0)
) STRICT;

CREATE TABLE location (
  id INTEGER PRIMARY KEY,
  root TEXT NOT NULL REFERENCES root(name),
  relpath TEXT NOT NULL CHECK (relpath NOT LIKE '/%' AND relpath NOT LIKE '..%'),
  artifact_id INTEGER REFERENCES artifact(id),
  size INTEGER,
  mtime REAL,
  verified_at TEXT,
  missing_at TEXT,
  UNIQUE (root, relpath)
) STRICT;

CREATE TRIGGER location_is_written_once BEFORE UPDATE OF artifact_id ON location
WHEN OLD.artifact_id IS NOT NULL AND NEW.artifact_id IS NOT OLD.artifact_id
BEGIN
  SELECT RAISE(ABORT, 'a location is written once: other bytes at the same place are a new place');
END;

-- reusable source tracks (Stage 0) ------------------------------------------------------------------------------------
CREATE TABLE source_track (
  id INTEGER PRIMARY KEY,
  slug TEXT NOT NULL UNIQUE,
  source_location_id INTEGER NOT NULL REFERENCES location(id),
  source_artifact_id INTEGER NOT NULL REFERENCES artifact(id),
  prep_mode TEXT NOT NULL DEFAULT 'passthrough' CHECK (prep_mode IN ('roformer_vocal', 'passthrough')),
  window_frames INTEGER NOT NULL CHECK (window_frames IN (39, 90, 141, 192, 243, 294, 345)),
  context_frames INTEGER NOT NULL CHECK (context_frames IN (0, 39, 90) AND context_frames < window_frames),
  stride_frames INTEGER NOT NULL CHECK (stride_frames > 0),
  context_audio_steps INTEGER NOT NULL CHECK (context_audio_steps >= 0),
  target_rms_db REAL NOT NULL DEFAULT -17.0,
  peak_cap REAL NOT NULL DEFAULT 0.95,
  max_gain_db REAL NOT NULL DEFAULT 12.0,
  instrumental_thresh REAL NOT NULL DEFAULT 0.08,
  fade_ms REAL NOT NULL DEFAULT 20.0,
  n_windows INTEGER,
  total_frames INTEGER,
  total_samples_32k INTEGER,
  rem800 INTEGER,
  global_mix_gain_db REAL,
  global_voc_gain_db REAL,
  full_mix_location_id INTEGER REFERENCES location(id),
  full_voc_location_id INTEGER REFERENCES location(id),
  output_relpath TEXT NOT NULL,
  created_at TEXT NOT NULL
) STRICT;

CREATE TABLE track_edit (
  id INTEGER PRIMARY KEY,
  track_id INTEGER NOT NULL REFERENCES source_track(id),
  ord INTEGER NOT NULL CHECK (ord >= 0),
  kind TEXT NOT NULL CHECK (kind IN ('slice', 'gap', 'tail', 'mute_voc')),
  start_s REAL,
  end_s REAL,
  duration_s REAL,
  UNIQUE (track_id, ord),
  CHECK (
    (kind IN ('slice', 'mute_voc') AND start_s IS NOT NULL AND end_s IS NOT NULL AND end_s > start_s)
    OR
    (kind IN ('gap', 'tail') AND duration_s IS NOT NULL AND duration_s > 0.0)
  )
) STRICT;

CREATE TABLE track_window (
  track_id INTEGER NOT NULL REFERENCES source_track(id),
  window_idx INTEGER NOT NULL CHECK (window_idx >= 0),
  name TEXT NOT NULL,
  start_frame INTEGER NOT NULL,
  end_frame INTEGER NOT NULL,
  new_start_frame INTEGER NOT NULL,
  start_s REAL NOT NULL,
  end_s REAL NOT NULL,
  new_start_s REAL NOT NULL,
  voc_active_frac REAL NOT NULL,
  is_instrumental INTEGER NOT NULL CHECK (is_instrumental IN (0, 1)),
  mix_location_id INTEGER NOT NULL REFERENCES location(id),
  voc_location_id INTEGER NOT NULL REFERENCES location(id),
  PRIMARY KEY (track_id, window_idx)
) STRICT;

-- reusable target performers ------------------------------------------------------------------------------------------
CREATE TABLE performer (
  id INTEGER PRIMARY KEY,
  slug TEXT NOT NULL UNIQUE,
  subject_def TEXT NOT NULL,
  stage_def TEXT NOT NULL,
  style_preamble TEXT NOT NULL,
  soundscape TEXT NOT NULL,
  audio1_desc TEXT NOT NULL,
  created_at TEXT NOT NULL
) STRICT;

CREATE TABLE performer_ref (
  performer_id INTEGER NOT NULL REFERENCES performer(id),
  role TEXT NOT NULL CHECK (role IN ('picture', 'ref_audio_1')),
  ord INTEGER NOT NULL CHECK (ord >= 0),
  location_id INTEGER NOT NULL REFERENCES location(id),
  artifact_id INTEGER NOT NULL REFERENCES artifact(id),
  duration_s REAL,
  PRIMARY KEY (performer_id, role, ord)
) STRICT;

-- projects (track x performer x settings) -----------------------------------------------------------------------------
CREATE TABLE project (
  id INTEGER PRIMARY KEY,
  slug TEXT NOT NULL UNIQUE,
  track_id INTEGER NOT NULL REFERENCES source_track(id),
  performer_id INTEGER NOT NULL REFERENCES performer(id),
  width INTEGER NOT NULL DEFAULT 1024 CHECK (width > 0),
  height INTEGER NOT NULL DEFAULT 768 CHECK (height > 0),
  base_seed INTEGER NOT NULL DEFAULT 910427311,
  steps INTEGER NOT NULL DEFAULT 28 CHECK (steps > 0),
  pass1_backend TEXT NOT NULL DEFAULT 'base28' CHECK (pass1_backend IN ('pika6', 'base28')),
  pass2_backend TEXT NOT NULL DEFAULT 'base28' CHECK (pass2_backend IN ('base28', 'base28_fvc_fp8', 'base28_fvc_int4', 'base28_fvc_bf16')),
  pass2_cache_refresh_every INTEGER NOT NULL DEFAULT 0 CHECK (pass2_cache_refresh_every >= 0),
  pass3_backend TEXT NOT NULL DEFAULT 'base28' CHECK (pass3_backend IN ('pika6', 'base28')),
  split_block INTEGER NOT NULL DEFAULT 38,
  melody_gain_early REAL NOT NULL DEFAULT 1.6,
  melody_gain_late REAL NOT NULL DEFAULT 0.0,
  timbre_gain_early REAL NOT NULL DEFAULT 0.25,
  timbre_gain_late REAL NOT NULL DEFAULT 2.5,
  melody_end_percent REAL NOT NULL DEFAULT 0.40,
  melody_clean_level REAL NOT NULL DEFAULT 1.0,
  output_relpath TEXT NOT NULL UNIQUE CHECK (output_relpath NOT LIKE '/%' AND output_relpath NOT LIKE '..%'),
  created_at TEXT NOT NULL
) STRICT;

-- append-only prompts & per-window seed overrides ---------------------------------------------------------------------
CREATE TABLE prompt_rev (
  id INTEGER PRIMARY KEY,
  project_id INTEGER NOT NULL REFERENCES project(id),
  window_idx INTEGER NOT NULL CHECK (window_idx >= 0),
  stage TEXT NOT NULL CHECK (stage IN ('pass1', 'pass2', 'pass3')),
  rev INTEGER NOT NULL CHECK (rev >= 1),
  body TEXT NOT NULL,
  sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
  note TEXT,
  created_at TEXT NOT NULL,
  UNIQUE (project_id, window_idx, stage, rev)
) STRICT;

CREATE TABLE window_seed (
  id INTEGER PRIMARY KEY,
  project_id INTEGER NOT NULL REFERENCES project(id),
  window_idx INTEGER NOT NULL CHECK (window_idx >= 0),
  stage TEXT NOT NULL CHECK (stage IN ('pass1', 'pass2', 'pass3')),
  ord INTEGER NOT NULL CHECK (ord >= 1),
  seed INTEGER NOT NULL,
  reason TEXT,
  created_at TEXT NOT NULL,
  UNIQUE (project_id, window_idx, stage, ord)
) STRICT;

-- execution runs, provenance & metrics --------------------------------------------------------------------------------
CREATE TABLE run (
  id INTEGER PRIMARY KEY,
  project_id INTEGER NOT NULL REFERENCES project(id),
  stage TEXT NOT NULL CHECK (stage IN ('prepare', 'pass1', 'pass2', 'stitch_pass2', 'pass3', 'stitch_pass3', 'audit')),
  window_idx INTEGER,
  input_hash TEXT NOT NULL CHECK (length(input_hash) = 64),
  recipe_version INTEGER NOT NULL CHECK (recipe_version >= 1),
  backend TEXT NOT NULL,
  seed INTEGER,
  prompt_rev_id INTEGER REFERENCES prompt_rev(id),
  status TEXT NOT NULL CHECK (status IN ('running', 'done', 'failed', 'rejected')),
  is_standing INTEGER NOT NULL DEFAULT 0 CHECK (is_standing IN (0, 1)),
  comfy_prompt_id TEXT,
  elapsed_s REAL,
  git_sha TEXT,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  error_text TEXT,
  CHECK (NOT (is_standing = 1 AND status != 'done'))
) STRICT;

CREATE UNIQUE INDEX run_one_standing
  ON run (project_id, stage, COALESCE(window_idx, -1))
  WHERE is_standing = 1;

CREATE TABLE run_input (
  run_id INTEGER NOT NULL REFERENCES run(id),
  role TEXT NOT NULL,
  ord INTEGER NOT NULL DEFAULT 0 CHECK (ord >= 0),
  location_id INTEGER NOT NULL REFERENCES location(id),
  artifact_id INTEGER NOT NULL REFERENCES artifact(id),
  PRIMARY KEY (run_id, role, ord)
) STRICT;

CREATE TABLE run_output (
  run_id INTEGER NOT NULL REFERENCES run(id),
  role TEXT NOT NULL,
  ord INTEGER NOT NULL DEFAULT 0 CHECK (ord >= 0),
  location_id INTEGER NOT NULL REFERENCES location(id),
  artifact_id INTEGER NOT NULL REFERENCES artifact(id),
  PRIMARY KEY (run_id, role, ord)
) STRICT;

CREATE TABLE seam_metric (
  run_id INTEGER NOT NULL REFERENCES run(id),
  seam_idx INTEGER NOT NULL CHECK (seam_idx >= 0),
  from_window INTEGER NOT NULL CHECK (from_window >= 0),
  to_window INTEGER NOT NULL CHECK (to_window >= 0),
  overlap_corr REAL NOT NULL,
  prev_ov_rms_db REAL NOT NULL,
  curr_ov_rms_db REAL NOT NULL,
  rem800 INTEGER NOT NULL,
  PRIMARY KEY (run_id, seam_idx)
) STRICT;

CREATE TABLE audit_metric (
  run_id INTEGER PRIMARY KEY REFERENCES run(id),
  duration_s REAL,
  rms_db REAL,
  peak_dbfs REAL,
  hf_cliff_hz REAL,
  lead_in_ratio_db REAL,
  lr_full REAL,
  lr_vocal REAL,
  cpp_db_med REAL,
  flatness_1_4k_med REAL,
  crest_db REAL,
  chroma_lift REAL,
  onset_r_0 REAL,
  delta_lt120_db REAL,
  delta_1k_3k_db REAL
) STRICT;

-- standing views ------------------------------------------------------------------------------------------------------
CREATE VIEW prompt_standing AS
SELECT p.*
FROM prompt_rev AS p
WHERE p.rev = (
  SELECT MAX(p2.rev)
  FROM prompt_rev AS p2
  WHERE p2.project_id = p.project_id
    AND p2.window_idx = p.window_idx
    AND p2.stage = p.stage
);

CREATE VIEW window_seed_standing AS
SELECT s.*
FROM window_seed AS s
WHERE s.ord = (
  SELECT MAX(s2.ord)
  FROM window_seed AS s2
  WHERE s2.project_id = s.project_id
    AND s2.window_idx = s.window_idx
    AND s2.stage = s.stage
);

CREATE VIEW run_standing AS
SELECT * FROM run WHERE is_standing = 1;
