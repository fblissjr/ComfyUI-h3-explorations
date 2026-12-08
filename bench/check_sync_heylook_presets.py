#!/usr/bin/env python3
"""Offline checks for `bench/sync_heylook_presets.py`: catalog, exact matching, param preservation, `--prefix`, auth, & downstream inheritance."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import REPO, case, finish  # noqa: E402
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import heylook_client as _hc  # noqa: E402
import sync_heylook_presets as shp  # noqa: E402


def _mock_client(remote_presets: list[dict], ops: list[tuple[str, str, dict | None]]) -> httpx.Client:
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/v1/presets":
            ops.append(("GET", path, None))
            return httpx.Response(200, json={"presets": remote_presets, "total": len(remote_presets)})
        if request.method == "POST" and path == "/v1/presets":
            body = json.loads(request.content.decode("utf-8"))
            ops.append(("POST", path, body))
            new_row = {"id": f"id-{len(remote_presets) + 1}", **body}
            remote_presets.append(new_row)
            return httpx.Response(201, json=new_row)
        if request.method == "PUT" and path.startswith("/v1/presets/"):
            pid = path.rsplit("/", 1)[-1]
            body = json.loads(request.content.decode("utf-8"))
            ops.append(("PUT", path, body))
            for row in remote_presets:
                if row["id"] == pid:
                    row["name"] = body["name"]
                    row["system_prompt"] = body["system_prompt"]
                    if "params" in body:
                        row["params"] = body["params"]
                    return httpx.Response(200, json=row)
            return httpx.Response(404, json={"detail": "not found"})
        return httpx.Response(404, json={"detail": f"unhandled {request.method} {path}"})

    return httpx.Client(transport=httpx.MockTransport(_handler), trust_env=False)


def check_catalog_and_fenced_blocks() -> str:
    assert shp.PRESETS_MANIFEST == REPO / "docs" / "system_prompts" / "presets.toml"
    assert shp.PRESETS_MANIFEST.is_file()
    reloaded = shp.load_preset_catalog(shp.PRESETS_MANIFEST, repo=REPO)
    assert reloaded == shp.PRESET_CATALOG and len(reloaded) == 21, len(reloaded)

    specs = shp.filter_catalog(None, repo=REPO)
    assert len(specs) == 21, len(specs)
    texts: dict[str, str] = {}
    for spec in specs:
        assert spec.rel_path.startswith("docs/system_prompts/"), spec.rel_path
        txt = shp.read_spec_text(spec, repo=REPO)
        assert len(txt) > 80, (spec.name, len(txt))
        assert not txt.startswith("```"), (spec.name, txt[:40])
        texts[spec.name] = txt
    assert "scene_caption:" in texts["h3-director-reticle-suggest"]
    assert "<d>[Language]" in texts["h3-query-router-dub"]
    assert "overall_soundscape:" in texts["h3-query-router-soundscape"]
    assert shp.format_target_name("h3-video-ref2va", "h3app_") == "h3app_video_ref2va"
    assert shp.format_target_name("h3-image-edit", "h3app_") == "h3app_image_edit"
    assert shp.format_target_name("h3-control-vector", "h3app_") == "h3app_control_vector"
    assert shp.format_target_name("h3-director-reticle-suggest", "h3app_") == "h3app_director_reticle_suggest"
    assert shp.format_target_name("h3-query-router-dub", "h3app_") == "h3app_query_router_dub"
    assert shp.format_target_name("h3-query-router-soundscape", "h3app_") == "h3app_query_router_soundscape"

    # Verify manifest-relative path resolution + optional fenced_block_index loading
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sub = td_p / "prompts" / "nested"
        sub.mkdir(parents=True)
        (sub / "fenced.md").write_text(
            "Intro\n```text\nBlock zero text.\n```\n```text\nBlock one text.\n```\n",
            encoding="utf-8",
        )
        manifest = td_p / "prompts" / "presets.toml"
        manifest.write_text(
            '[[presets]]\nname = "demo-fenced"\ngroup = "demo"\n'
            'path = "nested/fenced.md"\ndescription = "Demo fenced"\nfenced_block_index = 1\n',
            encoding="utf-8",
        )
        demo_specs = shp.load_preset_catalog(manifest, repo=td_p)
        assert len(demo_specs) == 1 and demo_specs[0].rel_path == "prompts/nested/fenced.md"
        assert shp.read_spec_text(demo_specs[0], repo=td_p) == "Block one text."

    return "21 presets.toml catalog entries (manifest-relative + fenced_block_index) load & format names"


def check_exact_matching_and_param_preservation() -> str:
    # Existing underscore `h3_image_t2i` MUST NOT match hyphenated `h3-image-t2i`.
    # Sync writes canonical `.md` prompts verbatim (stripping any legacy HTML sentinels),
    # omits `"params"` on PUT unless `--reset-params` is passed (never stripping remote sampler
    # keys such as `loop_contrast` / `layer_contrast`), and prints `Params:` diffs on `--reset-params`.
    assert shp.DEFAULT_PRESET_PARAMS == {}, shp.DEFAULT_PRESET_PARAMS
    assert {"loop_contrast", "layer_contrast"} <= shp.VALID_PRESET_PARAM_KEYS
    assert shp.sanitize_preset_params(
        {"temperature": 0.42, "loop_contrast": 0.25, "layer_contrast": 0.15, "bogus_key": 99, "top_p": None}
    ) == {"temperature": 0.42, "loop_contrast": 0.25, "layer_contrast": 0.15}

    legacy_pre = "<!-- H3_LOCAL_PREAMBLE_START -->\nFavor 35mm film grain.\n<!-- H3_LOCAL_PREAMBLE_END -->"
    legacy_add = "<!-- H3_LOCAL_ADDENDUM_START -->\nPreserve subject lighting.\n<!-- H3_LOCAL_ADDENDUM_END -->"
    remote = [
        {
            "id": "p-ph3",
            "name": "h3_image_t2i",
            "system_prompt": "EXISTING P-H3 PROMPT (must stay untouched)",
            "params": {"temperature": 0.6},
        },
        {
            "id": "p-native-edit",
            "name": "h3-image-edit",
            "system_prompt": f"{legacy_pre}\n\nOutdated body text that must be replaced.\n\n{legacy_add}\n",
            "params": {"temperature": 0.42, "loop_contrast": 0.3, "layer_contrast": 0.2, "top_p": None},
        },
        {
            "id": "p-unfenced",
            "name": "h3-image-t2i-ar",
            "system_prompt": "Outdated intro.\n\n1. Opening framing:\nOld text.\n",
            "params": {},
        },
    ]
    ops: list[tuple[str, str, dict | None]] = []
    client = _mock_client(remote, ops)
    specs = shp.filter_catalog(["h3-image-t2i", "h3-image-edit", "h3-image-t2i-ar"], repo=REPO)
    edit_spec = next(s for s in specs if s.name == "h3-image-edit")

    # Default (overwrite=False): insert missing presets only with sparse {}; skip existing without PUT!
    acts_default = shp.execute_sync("http://127.0.0.1:8080", specs, apply=False, client=client, repo=REPO)
    assert all(m == "GET" for m, _, _ in ops), ops
    by_def = {a.target_name: a for a in acts_default}
    assert by_def["h3-image-t2i"].action == "create"
    assert by_def["h3-image-t2i"].new_params == {}
    assert by_def["h3-image-edit"].action == "skip_existing"
    assert by_def["h3-image-t2i-ar"].action == "skip_existing"

    ops.clear()
    acts_insert = shp.execute_sync("http://127.0.0.1:8080", specs, apply=True, client=client, repo=REPO)
    by_ins = {a.target_name: a for a in acts_insert}
    assert by_ins["h3-image-t2i"].action == "create"
    assert by_ins["h3-image-t2i"].new_params == {}
    assert by_ins["h3-image-edit"].action == "skip_existing"
    assert by_ins["h3-image-t2i-ar"].action == "skip_existing"
    assert [m for m, _, _ in ops] == ["GET", "POST"], ops
    assert ops[1][2]["params"] == {}
    assert "Outdated body text that must be replaced." in remote[1]["system_prompt"]
    assert "Old text." in remote[2]["system_prompt"]

    # Apply with overwrite=True (no --reset-params): replaces prompt verbatim, OMITS "params" on PUT
    ops.clear()
    acts_put = shp.execute_sync(
        "http://127.0.0.1:8080", specs, apply=True, overwrite=True, client=client, repo=REPO
    )
    by_put = {a.target_name: a for a in acts_put}
    assert by_put["h3-image-t2i"].action == "unchanged"
    assert remote[0]["system_prompt"] == "EXISTING P-H3 PROMPT (must stay untouched)"
    assert by_put["h3-image-edit"].action == "update"
    assert by_put["h3-image-edit"].new_system_prompt == shp.read_spec_text(edit_spec, repo=REPO)
    assert "H3_LOCAL_PREAMBLE" not in by_put["h3-image-edit"].new_system_prompt
    assert "H3_LOCAL_ADDENDUM" not in by_put["h3-image-edit"].new_system_prompt
    assert "Outdated body text that must be replaced." not in by_put["h3-image-edit"].new_system_prompt
    assert "Old text." not in by_put["h3-image-t2i-ar"].new_system_prompt

    put_ops = [(p, b) for m, p, b in ops if m == "PUT"]
    assert len(put_ops) == 2, ops
    for _path, pbody in put_ops:
        assert "params" not in pbody, f"PUT without --reset-params must omit params: {pbody}"
    # Remote sampler knobs (including loop_contrast & layer_contrast) remain untouched on server!
    assert remote[1]["params"]["temperature"] == 0.42
    assert remote[1]["params"]["loop_contrast"] == 0.3
    assert remote[1]["params"]["layer_contrast"] == 0.2

    # Re-plan without --reset-params: prompt matches, so even with non-empty remote params -> unchanged!
    ops.clear()
    acts_after = shp.execute_sync("http://127.0.0.1:8080", specs, apply=False, overwrite=True, client=client, repo=REPO)
    assert all(a.action == "unchanged" and a.diff_text == "" for a in acts_after), [
        (a.target_name, a.action, a.diff_text) for a in acts_after
    ]

    # Params-only diff with --reset-params (prompts already identical): diff_text MUST show Params: diff!
    ops.clear()
    acts_reset_dry = shp.execute_sync(
        "http://127.0.0.1:8080", specs, apply=False, overwrite=False, reset_params=True, client=client, repo=REPO
    )
    by_rd = {a.target_name: a for a in acts_reset_dry}
    assert by_rd["h3-image-t2i"].action == "unchanged" and by_rd["h3-image-t2i"].diff_text == ""
    assert by_rd["h3-image-t2i-ar"].action == "unchanged" and by_rd["h3-image-t2i-ar"].diff_text == ""
    assert by_rd["h3-image-edit"].action == "skip_existing"
    assert by_rd["h3-image-edit"].new_params == {}
    assert by_rd["h3-image-edit"].diff_text.startswith("Params:\n"), by_rd["h3-image-edit"].diff_text
    assert '"loop_contrast": 0.3' in by_rd["h3-image-edit"].diff_text
    assert '"temperature": 0.42' in by_rd["h3-image-edit"].diff_text

    # Apply with --overwrite --reset-params: PUT sends "params": {} and resets remote params
    ops.clear()
    acts_reset_apply = shp.execute_sync(
        "http://127.0.0.1:8080", specs, apply=True, overwrite=True, reset_params=True, client=client, repo=REPO
    )
    by_ra = {a.target_name: a for a in acts_reset_apply}
    assert by_ra["h3-image-edit"].action == "update"
    reset_puts = [(p, b) for m, p, b in ops if m == "PUT"]
    assert len(reset_puts) == 1 and reset_puts[0][1].get("params") == {}, reset_puts
    assert remote[1]["params"] == {}

    assert shp.main(["--list", "--overwrite"]) == 0
    return "insert-only default with sparse {}, prompt-only PUT preserves remote params (incl. loop/layer_contrast), & --reset-params emits Params: diffs"


def check_prefix_and_idempotency() -> str:
    remote = [
        {
            "id": "p-existing",
            "name": "h3_native_t2i",
            "system_prompt": "Untouched pre-existing user preset.",
            "params": {"temperature": 0.77},
        }
    ]
    ops: list[tuple[str, str, dict | None]] = []
    client = _mock_client(remote, ops)

    specs = shp.filter_catalog(None, repo=REPO)
    assert len(specs) == 21
    a1 = shp.execute_sync(
        "http://127.0.0.1:8080",
        specs,
        apply=True,
        prefix="h3app_",
        client=client,
        repo=REPO,
    )
    assert len(a1) == 21 and all(a.action == "create" for a in a1), [(a.target_name, a.action) for a in a1]
    assert all(a.target_name.startswith("h3app_") for a in a1)
    assert all(a.new_params == shp.DEFAULT_PRESET_PARAMS for a in a1)
    remote_names = {r["name"] for r in remote}
    assert "h3app_local_overlay" not in remote_names
    assert remote[0]["system_prompt"] == "Untouched pre-existing user preset."
    assert all("<!-- H3_LOCAL_" not in r["system_prompt"] for r in remote)
    created_rows = [r for r in remote if str(r.get("name", "")).startswith("h3app_")]
    assert len(created_rows) == 21 and all(r["params"] == shp.DEFAULT_PRESET_PARAMS for r in created_rows)

    # Re-run must be 100% unchanged and perform 0 writes
    ops.clear()
    a2 = shp.execute_sync(
        "http://127.0.0.1:8080",
        specs,
        apply=True,
        prefix="h3app_",
        client=client,
        repo=REPO,
    )
    assert len(a2) == 21 and all(a.action == "unchanged" for a in a2), [(a.target_name, a.action) for a in a2]
    assert ops == [("GET", "/v1/presets", None)], ops

    # Removed --overlays flag and 'overlay' filter selector must fail fast
    try:
        shp.main(["--overlays", "nonexistent_overlays.toml", "--list"])
        raise AssertionError("expected SystemExit for removed --overlays flag")
    except SystemExit as exc:
        assert exc.code == 2, exc

    try:
        shp.filter_catalog(["overlay"], repo=REPO)
        raise AssertionError("expected ValueError for removed 'overlay' selector")
    except ValueError:
        pass

    return "21 h3app_* canonical presets create cleanly with 0 sentinel comments, re-sync with 0 diffs, and reject removed --overlays/overlay"


def check_access_gate_auth_forwarding() -> str:
    import json
    import os
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from bench import sync_heylook_presets as ps

    secret = "hlk_sync_secret_987"
    seen: list[tuple[str, str, str | None]] = []

    class _AuthHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return

        def _json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self, method: str) -> bool:
            got = self.headers.get("x-api-key")
            seen.append((method, self.path, got))
            if got != secret:
                self._json(
                    401,
                    {"error": {"type": "authentication_error", "code": "auth_required", "message": "auth required"}},
                )
                return False
            return True

        def do_GET(self):
            if not self._check_auth("GET"):
                return
            self._json(
                200,
                {
                    "presets": [
                        {
                            "id": "p-upd",
                            "name": ps.format_target_name("h3-image-t2i", ""),
                            "system_prompt": "OUTDATED",
                            "params": {},
                        }
                    ]
                },
            )

        def do_POST(self):
            if not self._check_auth("POST"):
                return
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            self._json(201, {"id": "p-new"})

        def do_PUT(self):
            if not self._check_auth("PUT"):
                return
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            self._json(200, {"id": "p-upd"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AuthHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    prev_key = os.environ.get("HEYLOOK_API_KEY")
    prev_kfile = os.environ.get("HEYLOOK_API_KEY_FILE")
    prev_h3_kfile = os.environ.get("H3_HEYLOOK_API_KEY_FILE")
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        specs = ps.filter_catalog(["h3-image-t2i", "h3-image-t2i-design"])
        assert len(specs) == 2

        # 0. Control: --api-key CLI flag is refused so secrets never appear on argv
        try:
            ps.main(["--api-key", secret, "--list"])
            raise AssertionError("expected SystemExit for removed --api-key flag")
        except SystemExit as exc:
            assert exc.code == 2, exc

        # 1. Missing key -> 401 PermissionError without issuing any writes
        os.environ.pop("HEYLOOK_API_KEY", None)
        os.environ.pop("H3_HEYLOOK_API_KEY_FILE", None)
        os.environ["HEYLOOK_API_KEY_FILE"] = ""
        try:
            ps.execute_sync(base, specs, apply=True)
            raise AssertionError("expected PermissionError on 401")
        except PermissionError as exc:
            assert "401" in str(exc) and secret not in str(exc), exc
        assert not any(m in ("POST", "PUT") for m, _p, _k in seen), seen

        # 2. Programmatic api_key arg works with default overwrite=False (GET + POST only, zero PUT)
        seen.clear()
        actions_arg = ps.execute_sync(base, specs, apply=True, api_key=secret)
        assert len(actions_arg) == 2 and all(k == secret for _m, _p, k in seen), (actions_arg, seen)
        assert [m for m, _p, _k in seen] == ["GET", "POST"], seen
        assert [a.action for a in actions_arg] == ["skip_existing", "create"], [a.action for a in actions_arg]

        # 3. HEYLOOK_API_KEY + overwrite=True forwards x-api-key on GET, PUT, and POST
        seen.clear()
        os.environ["HEYLOOK_API_KEY"] = secret
        actions = ps.execute_sync(base, specs, apply=True, overwrite=True)
        assert len(actions) == 2 and all(k == secret for _m, _p, k in seen), (actions, seen)
        assert any(m == "PUT" for m, _p, _k in seen) and any(m == "POST" for m, _p, _k in seen), seen
    finally:
        srv.shutdown()
        srv.server_close()
        if prev_key is None:
            os.environ.pop("HEYLOOK_API_KEY", None)
        else:
            os.environ["HEYLOOK_API_KEY"] = prev_key
        if prev_kfile is None:
            os.environ.pop("HEYLOOK_API_KEY_FILE", None)
        else:
            os.environ["HEYLOOK_API_KEY_FILE"] = prev_kfile
        if prev_h3_kfile is None:
            os.environ.pop("H3_HEYLOOK_API_KEY_FILE", None)
        else:
            os.environ["H3_HEYLOOK_API_KEY_FILE"] = prev_h3_kfile
    return "sync_heylook_presets removes --api-key CLI flag, keeps programmatic api_key, forwards x-api-key, and fails fast on 401"


def check_downstream_auto_preset_inheritance() -> str:
    import os
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    import auto_edit_prompt as _aep
    import h3_image_nodes as _hin
    import h3_prompt_expander as _vexp
    from bench import sync_heylook_presets as ps

    assert _hc.DEFAULT_HEYLOOK_MODEL == "", f"expected empty Auto default, got {_hc.DEFAULT_HEYLOOK_MODEL!r}"
    remote_presets: list[dict] = []
    posted_bodies: list[dict] = []

    sample_video = (
        "integrated_multimodal_description:\n"
        "[Shot 1] Live-action, cinematic, a commuter walks steadily along a rain-wet brick platform toward "
        "a wooden kiosk under plain overcast skylight with sharp medium-to-deep focus and wet cotton coat folds. "
        "The quiet commuter (S1) looks at a ticket board and speaks calmly: <d>[English] Next train is five minutes.</d> "
        "[Shot 2] The camera cuts to a close-up of rain hitting copper awning flashing while footsteps crunch gravel cleanly.\n\n"
        "overall_soundscape:\nSteady light drizzle hits sheet metal and wet concrete beside distant rail hum.\n\n"
        "non_diegetic_music:\nN/A"
    )
    sample_2x = (
        "## section: integrated_multimodal_description\n"
        "[Shot 1] Live-action, cinematic, a commuter pauses beside a wet brick platform wall under cool overcast daylight.\n\n"
        "## axes\n"
        "visual_changed: true\naudio_changed: false\ndeforms_ref_silhouette: false\ntemporal_curve: whole_clip\n"
    )
    sample_img = (
        "[Shot 1] Wet cobblestones gleam outside an oak bakery doorway under flat overcast morning daylight.\n\n"
        "aspect_ratio: 4:3"
    )

    class _InheritHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return

        def _json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._json(200, {
                    "data": [
                        {"id": "cold-chat", "capabilities": ["chat", "vision"]},
                        {"id": "resident-vlm", "capabilities": ["chat", "vision"]},
                    ]
                })
                return
            if self.path == "/v1/system/metrics":
                self._json(200, {"models": {"resident-vlm": {"active": 0}}})
                return
            if self.path == "/v1/presets":
                self._json(200, {"presets": remote_presets, "total": len(remote_presets)})
                return
            self._json(404, {"detail": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/v1/presets":
                row = {"id": f"id-{len(remote_presets) + 1}", **body}
                remote_presets.append(row)
                self._json(201, row)
                return
            posted_bodies.append(body)
            sys_txt = str(body.get("system") or "")
            if "## section:" in sys_txt:
                reply = sample_2x
            elif "aspect_ratio:" in sys_txt:
                reply = sample_img
            else:
                reply = sample_video
            sse = (
                b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\"}}\n\n"
                + f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': reply}})}\n\n".encode("utf-8")
                + b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":10,\"output_tokens\":20}}\n\n"
                + b"event: message_stop\ndata: {\"type\":\"message_stop\",\"performance\":{\"generation_duration_ms\":50.0}}\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def do_PUT(self):
            pid = self.path.rsplit("/", 1)[-1]
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            for row in remote_presets:
                if row["id"] == pid:
                    row.update(body)
                    self._json(200, row)
                    return
            self._json(404, {"detail": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _InheritHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    prev_hl_model = os.environ.get("H3_HEYLOOK_MODEL")
    prev_hl_pfx = os.environ.get("H3_HEYLOOK_PRESET_PREFIX")
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        os.environ.pop("H3_HEYLOOK_PRESET_PREFIX", None)
        specs = ps.filter_catalog(["h3-video-t2va", "h3-auto-edit-sections", "h3-image-t2i-ar"], repo=REPO)
        ps.execute_sync(base, specs, apply=True, repo=REPO)
        assert len(remote_presets) == 3

        # Simulate manual edits made directly in heylook after syncing
        for row in remote_presets:
            row["system_prompt"] = f"{row['system_prompt']}\n\nMANUAL HEYLOOK EDIT."
            row["params"] = {"temperature": 0.44}

        os.environ.pop("H3_HEYLOOK_MODEL", None)
        v_res = _vexp.expand_video_prompt(
            prompt="Commuter on rainy brick platform.",
            mode="t2va",
            length=192,
            base_url=base,
            model="",
            preset="",
            use_cache=False,
        )
        assert posted_bodies[-1]["model"] == "resident-vlm", posted_bodies[-1]["model"]
        assert "MANUAL HEYLOOK EDIT." in posted_bodies[-1]["system"]
        assert posted_bodies[-1].get("temperature") == 0.44
        assert "sys=preset:h3-video-t2va" in v_res["report"], v_res["report"]

        a_res = _aep.run_auto_edit_rewrite(
            original=(
                "integrated_multimodal_description:\n"
                "[Shot 1] Live-action, cinematic, a commuter waits on a dry brick platform.\n\n"
                "overall_soundscape:\nQuiet morning breeze.\n\nnon_diegetic_music:\nN/A"
            ),
            edit_intent="Make the brick platform rain-wet.",
            base_url=base,
            model="",
            preset="",
            use_cache=False,
        )
        assert "MANUAL HEYLOOK EDIT." in posted_bodies[-1]["system"]
        assert posted_bodies[-1].get("temperature") == 0.44
        assert "sys=preset:h3-auto-edit-sections" in a_res["report"], a_res["report"]

        i_res = _hin.expand_image_prompt(
            prompt="Wet cobblestones outside oak bakery doorway.",
            base_url=base,
            mode="auto",
            model="",
            preset="",
        )
        assert i_res["shape"] == "4:3", i_res
        assert "MANUAL HEYLOOK EDIT." in posted_bodies[-1]["system"]
        assert posted_bodies[-1].get("temperature") == 0.44
        assert "sys=preset:h3-image-t2i-ar" in i_res["report"], i_res["report"]

        # Unsynced /v1/presets + stale H3_HEYLOOK_MODEL cleanly falls back to sys=local & resident-vlm
        remote_presets.clear()
        os.environ["H3_HEYLOOK_MODEL"] = "stale-removed-mac-model"
        v_fb = _vexp.expand_video_prompt(
            prompt="Commuter on rainy brick platform.",
            mode="t2va",
            length=192,
            base_url=base,
            model="",
            preset="",
            use_cache=False,
        )
        assert posted_bodies[-1]["model"] == "resident-vlm"
        assert "MANUAL HEYLOOK EDIT." not in posted_bodies[-1]["system"]
        assert "sys=local" in v_fb["report"], v_fb["report"]
    finally:
        srv.shutdown()
        srv.server_close()
        if prev_hl_model is None:
            os.environ.pop("H3_HEYLOOK_MODEL", None)
        else:
            os.environ["H3_HEYLOOK_MODEL"] = prev_hl_model
        if prev_hl_pfx is None:
            os.environ.pop("H3_HEYLOOK_PRESET_PREFIX", None)
        else:
            os.environ["H3_HEYLOOK_PRESET_PREFIX"] = prev_hl_pfx
    return "synced presets + params inherit automatically with preset='' and stale H3_HEYLOOK_MODEL falls back to Auto"


def check_insert_md_option() -> str:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        missing_p = td_p / "does_not_exist.md"
        try:
            shp.read_insert_md(missing_p)
            raise AssertionError("expected FileNotFoundError for missing --insert-md file")
        except FileNotFoundError:
            pass

        empty_p = td_p / "empty.md"
        empty_p.write_text("   \n\n  ", encoding="utf-8")
        try:
            shp.read_insert_md(empty_p)
            raise AssertionError("expected ValueError for empty --insert-md file")
        except ValueError:
            pass

        block_text = "Style directive:\nCommit to crisp tactile realism and honest material grain."
        insert_p = td_p / "insert_block.md"
        insert_p.write_text(f"\n  {block_text}  \r\n", encoding="utf-8")
        loaded = shp.read_insert_md(insert_p)
        assert loaded == block_text, loaded

        remote: list[dict] = []
        ops: list[tuple[str, str, dict | None]] = []
        client = _mock_client(remote, ops)
        specs = shp.filter_catalog(None, repo=REPO)

        # Verify exact placement on h3-image-t2i right below the private thinking block paragraph
        t2i_spec = next(s for s in specs if s.name == "h3-image-t2i")
        t2i_injected = shp.inject_prompt_block(shp.read_spec_text(t2i_spec, repo=REPO), loaded)
        expected_anchor = (
            "If you have a private thinking block, plan silently there—never include planning notes, "
            "bullet points, or commentary in your visible reply."
            f"\n\n{block_text}\n\nFollow these principles:"
        )
        assert expected_anchor in t2i_injected, t2i_injected[:600]

        # Verify clean insertion across all 21 catalog presets (thinking-block, Plan silently, and fallback presets)
        acts = shp.execute_sync(
            "http://127.0.0.1:8080",
            specs,
            apply=True,
            insert_text=loaded,
            client=client,
            repo=REPO,
        )
        assert len(acts) == 21 and all(a.action == "create" for a in acts)
        for act in acts:
            assert f"\n\n{block_text}\n\n" in act.new_system_prompt, act.target_name
            assert act.diff_text, act.target_name

        # Idempotent re-run with identical insert_text must report 21 unchanged & 0 writes
        ops.clear()
        acts_2 = shp.execute_sync(
            "http://127.0.0.1:8080",
            specs,
            apply=True,
            insert_text=loaded,
            client=client,
            repo=REPO,
        )
        assert len(acts_2) == 21 and all(a.action == "unchanged" for a in acts_2)
        assert ops == [("GET", "/v1/presets", None)], ops

        # Generalized placement modes: --insert-marker, --insert-after, --insert-before, --insert-at, --insert-strict
        sample = "Para 1 intro.\n\n## Rules\nRule body.\n\n<!-- SLOT -->\n\n## Output\nEmit plain text."
        assert shp.inject_prompt_block(sample, loaded, insert_marker="<!-- SLOT -->") == (
            f"Para 1 intro.\n\n## Rules\nRule body.\n\n{block_text}\n\n## Output\nEmit plain text."
        )
        assert shp.inject_prompt_block(sample, loaded, insert_after=r"^## Rules") == (
            f"Para 1 intro.\n\n## Rules\nRule body.\n\n{block_text}\n\n<!-- SLOT -->\n\n## Output\nEmit plain text."
        )
        assert shp.inject_prompt_block(sample, loaded, insert_before=r"^## Output") == (
            f"Para 1 intro.\n\n## Rules\nRule body.\n\n<!-- SLOT -->\n\n{block_text}\n\n## Output\nEmit plain text."
        )
        assert shp.inject_prompt_block(sample, loaded, insert_at="top").startswith(f"{block_text}\n\nPara 1 intro.")
        assert shp.inject_prompt_block(sample, loaded, insert_at="bottom").endswith(f"Emit plain text.\n\n{block_text}")
        assert shp.inject_prompt_block(sample, loaded, insert_at="after-first").startswith(
            f"Para 1 intro.\n\n{block_text}\n\n## Rules"
        )
        # Strict mode rejects missing marker/regex; non-strict falls back to after-first
        assert shp.inject_prompt_block(sample, loaded, insert_after=r"^## Missing").startswith(
            f"Para 1 intro.\n\n{block_text}\n\n## Rules"
        )
        for bad_kwargs in (
            {"insert_marker": "<!-- NOPE -->", "insert_strict": True},
            {"insert_after": r"^## Missing", "insert_strict": True},
            {"insert_before": r"^## Missing", "insert_strict": True},
            {"insert_after": r"^## Rules", "insert_before": r"^## Output"},
            {"insert_at": "middle"},
        ):
            try:
                shp.inject_prompt_block(sample, loaded, **bad_kwargs)
                raise AssertionError(f"expected ValueError for {bad_kwargs}")
            except ValueError:
                pass

        # CLI enforces placement flags require --insert-md and are mutually exclusive
        for bad_argv in (
            ["--insert-at", "top", "--list"],
            ["--insert-md", str(insert_p), "--insert-at", "top", "--insert-after", "^##", "--list"],
        ):
            try:
                shp.main(bad_argv)
                raise AssertionError(f"expected SystemExit for {bad_argv}")
            except SystemExit as exc:
                assert exc.code == 2, (bad_argv, exc)

    return "--insert-md supports default anchor + marker/after/before/at/strict placement, re-syncs idempotently, and rejects bad flags"


def main() -> int:
    case("catalog_and_fenced_blocks", check_catalog_and_fenced_blocks)
    case("exact_matching_and_param_preservation", check_exact_matching_and_param_preservation)
    case("prefix_and_idempotency", check_prefix_and_idempotency)
    case("access_gate_auth_forwarding", check_access_gate_auth_forwarding)
    case("downstream_auto_preset_inheritance", check_downstream_auto_preset_inheritance)
    case("insert_md_option", check_insert_md_option)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())
