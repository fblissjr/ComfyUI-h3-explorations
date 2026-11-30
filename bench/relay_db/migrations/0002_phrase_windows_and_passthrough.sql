-- Upgrade v1 databases created before passthrough/unchained/base28 defaults and add per-window keep_frames trims.

-- 1. Rebuild source_track with updated defaults and unchained context_frames = 0 / context_audio_steps = 0 checks.
CREATE TABLE source_track_new (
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

INSERT INTO source_track_new (
  id, slug, source_location_id, source_artifact_id, prep_mode,
  window_frames, context_frames, stride_frames, context_audio_steps,
  target_rms_db, peak_cap, max_gain_db, instrumental_thresh, fade_ms,
  n_windows, total_frames, total_samples_32k, rem800,
  global_mix_gain_db, global_voc_gain_db, full_mix_location_id, full_voc_location_id,
  output_relpath, created_at
)
SELECT
  id, slug, source_location_id, source_artifact_id, prep_mode,
  window_frames, context_frames, stride_frames, context_audio_steps,
  target_rms_db, peak_cap, max_gain_db, instrumental_thresh, fade_ms,
  n_windows, total_frames, total_samples_32k, rem800,
  global_mix_gain_db, global_voc_gain_db, full_mix_location_id, full_voc_location_id,
  output_relpath, created_at
FROM source_track;

DROP TABLE source_track;
ALTER TABLE source_track_new RENAME TO source_track;

-- 2. Rebuild track_window adding per-window 3k phrase trim length (keep_frames <= end_frame - start_frame).
CREATE TABLE track_window_new (
  track_id INTEGER NOT NULL REFERENCES source_track(id),
  window_idx INTEGER NOT NULL CHECK (window_idx >= 0),
  name TEXT NOT NULL,
  start_frame INTEGER NOT NULL,
  end_frame INTEGER NOT NULL,
  keep_frames INTEGER CHECK (keep_frames IS NULL OR (keep_frames >= 3 AND keep_frames % 3 = 0 AND keep_frames <= end_frame - start_frame)),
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

INSERT INTO track_window_new (
  track_id, window_idx, name, start_frame, end_frame, keep_frames,
  new_start_frame, start_s, end_s, new_start_s,
  voc_active_frac, is_instrumental, mix_location_id, voc_location_id
)
SELECT
  track_id, window_idx, name, start_frame, end_frame, (end_frame - start_frame),
  new_start_frame, start_s, end_s, new_start_s,
  voc_active_frac, is_instrumental, mix_location_id, voc_location_id
FROM track_window;

DROP TABLE track_window;
ALTER TABLE track_window_new RENAME TO track_window;

-- 3. Rebuild project with updated base28 / gain=1.6 / end=0.40 column defaults.
CREATE TABLE project_new (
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

INSERT INTO project_new (
  id, slug, track_id, performer_id, width, height, base_seed, steps,
  pass1_backend, pass2_backend, pass2_cache_refresh_every, pass3_backend,
  split_block, melody_gain_early, melody_gain_late,
  timbre_gain_early, timbre_gain_late, melody_end_percent, melody_clean_level,
  output_relpath, created_at
)
SELECT
  id, slug, track_id, performer_id, width, height, base_seed, steps,
  pass1_backend, pass2_backend, pass2_cache_refresh_every, pass3_backend,
  split_block, melody_gain_early, melody_gain_late,
  timbre_gain_early, timbre_gain_late, melody_end_percent, melody_clean_level,
  output_relpath, created_at
FROM project;

DROP TABLE project;
ALTER TABLE project_new RENAME TO project;
