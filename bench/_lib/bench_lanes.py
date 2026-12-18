"""Domain-lane classification for top-level `bench/` scripts and checks.

Shared by `bench/build_index.py` (which groups `bench/README.md` by domain
rather than filename verb prefix) and `bench/run_checks.py --lane <slug>`
(which runs only the checks in one or more domains).

Pure stdlib — no torch, no ComfyUI, no network.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LaneSpec:
    slug: str
    title: str
    anchor: str
    description: str
    parked: bool = False


LANES: tuple[LaneSpec, ...] = (
    LaneSpec(
        slug="audio",
        title="Audio & Covers",
        anchor="audio--covers",
        description="Audio prep, music covers, audio freeze/refine, sound cues, loudness, lip-sync & voice spans.",
    ),
    LaneSpec(
        slug="steering",
        title="Steering & Control Vectors",
        anchor="steering--control-vectors",
        description="Control vectors, LSE surgery, QueryRouter, edit guidance, encoder lens, live policy & sensors.",
    ),
    LaneSpec(
        slug="attention",
        title="Attention, Sol & Quantization",
        anchor="attention-sol--quantization",
        description="Sol-Attn, SageAttention, VSA, channel balance, LoRA/checkpoint quant, activation captures & DiT math.",
    ),
    LaneSpec(
        slug="image",
        title="Images (H3-Image)",
        anchor="images-h3-image",
        description="MiniMax-H3-Image weights, VAE conversion/tiles, studio & image workflows.",
    ),
    LaneSpec(
        slug="prompting",
        title="Prompting, Workflows & Preflight",
        anchor="prompting-workflows--preflight",
        description="Prompt grading/bank/catalogue, preflight, Ref2VA contracts, markers, Qwen grids & graph/widget checks.",
    ),
    LaneSpec(
        slug="studio",
        title="Studio & Director",
        anchor="studio--director",
        description="Spatial Director, director studio, MoGe-2 depth, depth beat masks, Heylook presets & film runners.",
    ),
    LaneSpec(
        slug="ops",
        title="Repo Hygiene, Evaluation & Ops",
        anchor="repo-hygiene-evaluation--ops",
        description="Doc links, inventory, commits, indexes, blind panels/evals, GPU gate, telemetry & environment.",
    ),
    LaneSpec(
        slug="masked_v2v",
        title="Masked V2V (Parked)",
        anchor="masked-v2v-parked",
        description="Parked masked video-to-video lane: SAM 3/Sapiens2 tracking, delivery tables, cast/shots/review pages & lane_db.",
        parked=True,
    ),
)

LANE_BY_SLUG: dict[str, LaneSpec] = {spec.slug: spec for spec in LANES}
LANE_SLUGS: tuple[str, ...] = tuple(spec.slug for spec in LANES)

# Exact stem overrides for cross-cutting or historically ambiguous script names
# (for example, `grade_channel_balance` is Sol INT8 Q/K balancing, not audio).
_EXACT_LANE: dict[str, str] = {
    "audit_h3_token_embeddings": "prompting",
    "blind_batch_add_audio": "ops",
    "build_cut_map": "masked_v2v",
    "check_bench_lanes": "ops",
    "check_bench_matches_shipped": "attention",
    "check_build_cut_map": "masked_v2v",
    "check_channel_balance": "attention",
    "check_clip_resolution": "ops",
    "check_doc_inventory": "ops",
    "check_graph_discovery": "prompting",
    "check_guide_latent": "audio",
    "check_inventory": "masked_v2v",
    "check_laid": "masked_v2v",
    "check_loader_fit": "masked_v2v",
    "check_lse_balance": "attention",
    "check_measure_blocks": "masked_v2v",
    "check_output_dir_resolution": "ops",
    "check_sidecar": "masked_v2v",
    "check_sound_and_sprite_nodes": "audio",
    "check_step_yaw": "masked_v2v",
    "check_strangers": "masked_v2v",
    "check_video_mask": "masked_v2v",
    "check_what_h3_got": "prompting",
    "clip_recipe_coverage": "prompting",
    "encode_format_ab": "ops",
    "grade_channel_balance": "attention",
    "grade_video_block_presentation": "prompting",
    "inventory": "masked_v2v",
    "laid": "masked_v2v",
    "make_sound_guide_wavs": "audio",
    "measure_block_period": "attention",
    "measure_blocks": "masked_v2v",
    "measure_clip_loudness": "audio",
    "measure_clip_resolution": "ops",
    "measure_dialogue_transcription": "audio",
    "measure_step_yaw": "masked_v2v",
    "o1_lossless_blocking": "ops",
    "probe_anchor_transfer": "audio",
    "probe_bucket2_seam_and_gain": "audio",
    "probe_bucket3_section_anchor": "audio",
    "probe_bucket4_lse_balance": "attention",
    "record_capture_inventory": "attention",
    "run_tau_sweep": "attention",
    "sidecar": "masked_v2v",
    "strangers": "masked_v2v",
    "what_h3_got": "prompting",
    # Steering scripts whose stems do not contain `steering` / `control_vector`
    "check_auto_edit_prompt": "steering",
    "check_edit_guidance": "steering",
    "check_h3_lens": "steering",
    "check_live_policy": "steering",
    "check_lse_surgery": "steering",
    "check_m1_m2_probes": "steering",
    "check_probe_h3_sensors": "steering",
    "check_query_router": "steering",
    "check_spatial_query_router": "steering",
    "check_video_lens": "steering",
    "edit_guidance_arms": "steering",
    "encoder_lens": "steering",
    "measure_edit_guider_mask_ab": "steering",
    "probe_dinov3_copy_freeze": "steering",
    "probe_h3_sensors": "steering",
    "probe_yin_f0_drift": "steering",
    "run_step0_critic_smoke": "steering",
    "video_lens": "steering",
    "stamp_vector_routing": "steering",
    "test_lse_surgery": "steering",
    "verify_pole_a_erasure": "steering",
    # Studio / Director scripts
    "check_camera_trajectory": "studio",
    "check_depth_beat_mask": "studio",
    "check_surfel_stage": "studio",
    "check_heylook_prompts": "studio",
    "check_measure_moge2_depth": "studio",
    "check_sync_heylook_presets": "studio",
    "measure_moge2_depth": "studio",
    "run_multishot_film_2026_11_23": "studio",
    "run_wave2_director_storyboard_redub": "studio",
    "run_zero_code_gpu_trio_2026_11_23": "studio",
    "sync_heylook_presets": "studio",
}

_MASKED_V2V_RE = re.compile(
    r"(?:^|_)(?:masked|mask_steps|sam3|sam31|sam3d|sam_memory|sapiens2|body_pose|subject|"
    r"head_reference|head_tube|crop_reference_to_head|cranium|face_points|lid_marks|hair_band|"
    r"pose_along_shot|render_against_original|region_against_plate|plate_restore|"
    r"assemble_delivery|rebuild_delivery|delivery_table|stack_delivery|stack_rows|"
    r"day_pieces|piece_gaps|recomposite|patch_render_window|join_stretches|"
    r"shots|shot_table|shot_parts|shot_coverage|shot_review_clips|shot_to_load|two_shot_load|"
    r"cast_file|others_present|who_is_who|who_page|who_view|said_on_shot|"
    r"lane_db|lane_record|run_lane_benchmark|runs_left|propose_runs|sweep_loads|"
    r"load_chain|load_text|look_carry|look_rooms|flags_before_render|flag_census|facts_pass|"
    r"frame_coverage|frame_sheet|frame_table|pick_frames|picks_against_answers|"
    r"page_answers|review_pages|renders_page|render_history|render_ledger|render_inventory|covered_items|"
    r"timeline_page|contact_sheets|clip_analysis|clip_folder|copy_sound|clip_signals|"
    r"capture_masked)(?:$|_)"
)

_ATTENTION_RE = re.compile(
    r"(?:^|_)(?:sol|solattn|sage|vsa|attention|attn|quant|lora|adaln|checkpoint|hybrid|pruning|"
    r"token_aug|token_routing|routing|dense_blocks|dense_block|exact_blocks|block_ops|"
    r"block_propagation|head_magnitudes|k_by_segment|qk_balance|time_warp|weight_outliers|"
    r"bake_realisation|merge_noise|merge_realisation|merge_rounding|distill|capture|captures|"
    r"clone_v|lowvram|kitchen_swiglu|rope_kitchen|track_b_lite|core_sparse|sparse_table|"
    r"cube_schedule|partition_delta|oracle_gate|vae_encoder_precision|vae_precision|"
    r"vae_decoders|keyframe_encode|encoder_quant|encoder_prefix_reuse|step_x0|x0_step|"
    r"settle_vs_delta|latent_path|convert_h3_bf16|convert_pika|model_contents|correctness|"
    r"bench_e2e_h3|tau_sweep)(?:$|_)"
)

_PROMPTING_RE = re.compile(
    r"(?:^|_)(?:prompt|prompts|preflight|reference|ref_rows|ref_prompt|marker|qwen|"
    r"camera_vocabulary|speaker_id|conditioning|length_ceiling|keyframe_canvas|"
    r"literal_widgets|schema_defaults|widget_deviations|node_ids|config_names|"
    r"generator_constants|graph_discovery|graph_values|model_files|vendor_config|"
    r"vhs_loaders|count_packed_rows|smoke_h3|diff_clip_graphs|shot_count_ablation|"
    r"shot_ablation|phaseb_grid|hf_first_frame|h3_encoder_loader)(?:$|_)"
)


def classify_script(path_or_name: str | Path) -> str:
    """Return the domain lane slug for a top-level `bench/` script filename or path."""
    stem = Path(path_or_name).stem.lower()
    if stem in _EXACT_LANE:
        return _EXACT_LANE[stem]

    if any(key in stem for key in ("h3_image", "image_studio")):
        return "image"

    if _MASKED_V2V_RE.search(stem):
        return "masked_v2v"

    toks = set(stem.split("_"))
    if toks & {"audio", "cover", "sound", "soundtrack"} or "voice_spans" in stem:
        return "audio"

    if toks & {"steering"} or "control_vector" in stem:
        return "steering"

    if toks & {"director", "moge2", "heylook"}:
        return "studio"

    if _ATTENTION_RE.search(stem):
        return "attention"

    if _PROMPTING_RE.search(stem):
        return "prompting"

    return "ops"


def parse_lanes(values: str | list[str]) -> list[str]:
    """Parse comma-separated or repeated lane slugs in canonical order; raise ValueError on unknown."""
    raw_items = [values] if isinstance(values, str) else list(values)
    requested: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            slug = part.strip().lower()
            if not slug:
                continue
            if slug not in LANE_BY_SLUG:
                unknown.append(slug)
                continue
            if slug not in seen:
                seen.add(slug)
                requested.append(slug)
    if unknown:
        valid = ", ".join(LANE_SLUGS)
        raise ValueError(f"unknown lane(s): {', '.join(unknown)} (valid: {valid})")
    return requested
