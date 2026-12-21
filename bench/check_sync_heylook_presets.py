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
            ops.append(("GET", path, dict(request.headers)))
            return httpx.Response(200, json={"presets": remote_presets, "total": len(remote_presets)})
        if request.method == "POST" and path == "/v1/presets":
            body = json.loads(request.content.decode("utf-8"))
            ops.append(("POST", path, {"body": body, "req_id": request.headers.get("X-Request-ID")}))
            new_row = {"id": f"id-{len(remote_presets) + 1}", **body}
            remote_presets.append(new_row)
            return httpx.Response(201, json=new_row)
        if request.method == "PUT" and path.startswith("/v1/presets/"):
            pid = path.rsplit("/", 1)[-1]
            body = json.loads(request.content.decode("utf-8"))
            ops.append(("PUT", path, {"body": body, "req_id": request.headers.get("X-Request-ID")}))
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
    assert reloaded == shp.PRESET_CATALOG and len(reloaded) == 22, len(reloaded)

    specs = shp.filter_catalog(None, repo=REPO)
    assert len(specs) == 22, len(specs)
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

    return "22 presets.toml catalog entries (manifest-relative + fenced_block_index) load & format names"


def check_exact_matching_and_param_preservation() -> str:
    # Existing underscore `h3_image_t2i` MUST NOT match hyphenated `h3-image-t2i`.
    # Sync writes canonical `.md` prompts verbatim (stripping any legacy HTML sentinels),
    # omits `"params"` on PUT unless `--reset-params` is passed (never stripping remote sampler
    # keys such as `top_n_sigma` / `layer_contrast`), and prints `Params:` diffs on `--reset-params`.
    assert shp.DEFAULT_PRESET_PARAMS == {}, shp.DEFAULT_PRESET_PARAMS
    assert {"top_n_sigma", "layer_contrast", "preserve_thinking", "thinking_prefix"} <= shp.VALID_PRESET_PARAM_KEYS
    assert "loop_contrast" not in shp.VALID_PRESET_PARAM_KEYS
    assert shp.sanitize_preset_params(
        {"temperature": 0.42, "top_n_sigma": 2.0, "layer_contrast": 0.15, "loop_contrast": 0.25, "bogus_key": 99, "top_p": None}
    ) == {"temperature": 0.42, "top_n_sigma": 2.0, "layer_contrast": 0.15}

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
            "params": {"temperature": 0.42, "top_n_sigma": 2.0, "layer_contrast": 0.2, "top_p": None},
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
    assert ops[1][2]["body"]["params"] == {}
    assert ops[1][2]["req_id"] and ops[1][2]["req_id"] != ops[0][2].get("x-request-id"), ops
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

    put_ops = [(p, b["body"]) for m, p, b in ops if m == "PUT"]
    assert len(put_ops) == 2, ops
    for _path, pbody in put_ops:
        assert "params" not in pbody, f"PUT without --reset-params must omit params: {pbody}"
    # Remote sampler knobs (including top_n_sigma & layer_contrast) remain untouched on server!
    assert remote[1]["params"]["temperature"] == 0.42
    assert remote[1]["params"]["top_n_sigma"] == 2.0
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
    assert '"top_n_sigma": 2.0' in by_rd["h3-image-edit"].diff_text
    assert '"temperature": 0.42' in by_rd["h3-image-edit"].diff_text

    # Apply with --overwrite --reset-params: PUT sends "params": {} and resets remote params
    ops.clear()
    acts_reset_apply = shp.execute_sync(
        "http://127.0.0.1:8080", specs, apply=True, overwrite=True, reset_params=True, client=client, repo=REPO
    )
    by_ra = {a.target_name: a for a in acts_reset_apply}
    assert by_ra["h3-image-edit"].action == "update"
    reset_puts = [(p, b["body"]) for m, p, b in ops if m == "PUT"]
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
    assert len(specs) == 22
    a1 = shp.execute_sync(
        "http://127.0.0.1:8080",
        specs,
        apply=True,
        prefix="h3app_",
        client=client,
        repo=REPO,
    )
    assert len(a1) == 22 and all(a.action == "create" for a in a1), [(a.target_name, a.action) for a in a1]
    assert all(a.target_name.startswith("h3app_") for a in a1)
    assert all(a.new_params == shp.DEFAULT_PRESET_PARAMS for a in a1)
    remote_names = {r["name"] for r in remote}
    assert "h3app_local_overlay" not in remote_names
    assert remote[0]["system_prompt"] == "Untouched pre-existing user preset."
    assert all("<!-- H3_LOCAL_" not in r["system_prompt"] for r in remote)
    created_rows = [r for r in remote if str(r.get("name", "")).startswith("h3app_")]
    assert len(created_rows) == 22 and all(r["params"] == shp.DEFAULT_PRESET_PARAMS for r in created_rows)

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
    assert len(a2) == 22 and all(a.action == "unchanged" for a in a2), [(a.target_name, a.action) for a in a2]
    assert len(ops) == 1 and ops[0][0] == "GET" and ops[0][1] == "/v1/presets", ops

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

    return "22 h3app_* canonical presets create cleanly with 0 sentinel comments, re-sync with 0 diffs, and reject removed --overlays/overlay"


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
        _hc.invalidate_heylook_discovery_cache(base)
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

        # Verify clean insertion across all 22 catalog presets (thinking-block, Plan silently, and fallback presets)
        acts = shp.execute_sync(
            "http://127.0.0.1:8080",
            specs,
            apply=True,
            insert_text=loaded,
            client=client,
            repo=REPO,
        )
        assert len(acts) == 22 and all(a.action == "create" for a in acts)
        for act in acts:
            assert f"\n\n{block_text}\n\n" in act.new_system_prompt, act.target_name
            assert act.diff_text, act.target_name

        # Idempotent re-run with identical insert_text must report 22 unchanged & 0 writes
        ops.clear()
        acts_2 = shp.execute_sync(
            "http://127.0.0.1:8080",
            specs,
            apply=True,
            insert_text=loaded,
            client=client,
            repo=REPO,
        )
        assert len(acts_2) == 22 and all(a.action == "unchanged" for a in acts_2)
        assert len(ops) == 1 and ops[0][0] == "GET" and ops[0][1] == "/v1/presets", ops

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
        # Numeric 1-based paragraph placement (N or paragraph:N; 1=top, 2=after-first)
        assert shp.inject_prompt_block(sample, loaded, insert_at="1") == shp.inject_prompt_block(
            sample, loaded, insert_at="top"
        )
        assert shp.inject_prompt_block(sample, loaded, insert_at="2") == shp.inject_prompt_block(
            sample, loaded, insert_at="after-first"
        )
        expected_p3 = f"Para 1 intro.\n\n## Rules\nRule body.\n\n{block_text}\n\n<!-- SLOT -->\n\n## Output\nEmit plain text."
        assert shp.inject_prompt_block(sample, loaded, insert_at="3") == expected_p3
        assert shp.inject_prompt_block(sample, loaded, insert_at=3) == expected_p3
        assert shp.inject_prompt_block(sample, loaded, insert_at="paragraph:3") == expected_p3
        # Paragraph N == len + 1 appends at bottom even in strict mode; N > len + 1 clamps unless strict
        assert shp.inject_prompt_block(sample, loaded, insert_at="5", insert_strict=True) == shp.inject_prompt_block(
            sample, loaded, insert_at="bottom"
        )
        assert shp.inject_prompt_block(sample, loaded, insert_at="99") == shp.inject_prompt_block(
            sample, loaded, insert_at="bottom"
        )
        # Strict mode rejects missing marker/regex and out-of-range paragraph; non-strict falls back
        assert shp.inject_prompt_block(sample, loaded, insert_after=r"^## Missing").startswith(
            f"Para 1 intro.\n\n{block_text}\n\n## Rules"
        )
        for bad_kwargs in (
            {"insert_marker": "<!-- NOPE -->", "insert_strict": True},
            {"insert_after": r"^## Missing", "insert_strict": True},
            {"insert_before": r"^## Missing", "insert_strict": True},
            {"insert_at": "99", "insert_strict": True},
            {"insert_after": r"^## Rules", "insert_before": r"^## Output"},
            {"insert_at": "middle"},
            {"insert_at": "0"},
            {"insert_at": 0},
            {"insert_at": "-1"},
            {"insert_at": "paragraph:0"},
            {"insert_at": True},
        ):
            try:
                shp.inject_prompt_block(sample, loaded, **bad_kwargs)
                raise AssertionError(f"expected ValueError for {bad_kwargs}")
            except ValueError:
                pass

        # CLI enforces placement flags require --insert-md, rejects invalid --insert-at, accepts numeric
        for bad_argv in (
            ["--insert-at", "top", "--list"],
            ["--insert-md", str(insert_p), "--insert-at", "top", "--insert-after", "^##", "--list"],
            ["--insert-md", str(insert_p), "--insert-at", "0", "--list"],
            ["--insert-md", str(insert_p), "--insert-at", "middle", "--list"],
        ):
            try:
                shp.main(bad_argv)
                raise AssertionError(f"expected SystemExit for {bad_argv}")
            except SystemExit as exc:
                assert exc.code == 2, (bad_argv, exc)
        assert shp.main(["--insert-md", str(insert_p), "--insert-at", "3", "--list"]) == 0
        assert shp.main(["--insert-md", str(insert_p), "--insert-at", "paragraph:3", "--list"]) == 0

    return "--insert-md supports default anchor + marker/after/before/at/strict placement, re-syncs idempotently, and rejects bad flags"


def check_steering_params_and_sync_params() -> str:
    assert "steering" not in _hc.VALID_PRESET_PARAM_KEYS
    try:
        _hc.validate_preset_params({"steering": {"calm": 0.5}}, strict=True, label="retired-test")
        raise AssertionError("expected ValueError for retired steering preset param")
    except ValueError:
        pass
    sanitized = shp.sanitize_preset_params(
        {"temperature": 0.4, "steering": {"calm": 1.5, "cinematic": -0.75}, "ignored_key": 123}
    )
    assert sanitized == {"temperature": 0.4}, sanitized

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_dir = td_p / "prompts"
        p_dir.mkdir(parents=True)
        (p_dir / "steer.md").write_text("System body for params test.", encoding="utf-8")
        bad_manifest = p_dir / "bad_presets.toml"
        bad_manifest.write_text(
            '[[presets]]\nname = "bad-steer"\ngroup = "demo"\npath = "steer.md"\ndescription = "Bad"\n'
            '[presets.params.steering]\ncalm = 0.8\n',
            encoding="utf-8",
        )
        try:
            shp.load_preset_catalog(bad_manifest, repo=td_p)
            raise AssertionError("expected ValueError for retired [presets.params.steering] in presets.toml")
        except ValueError:
            pass
        manifest = p_dir / "presets.toml"
        manifest.write_text(
            '[[presets]]\nname = "steer-preset"\ngroup = "demo"\npath = "steer.md"\ndescription = "Params"\n'
            '[[presets.system_media]]\ntype = "image"\n[presets.system_media.source]\ntype = "base64"\nmedia_type = "image/png"\ndata = "AA=="\n'
            '[presets.params]\ntemperature = 0.55\ntop_n_sigma = 2.0\n',
            encoding="utf-8",
        )
        specs = shp.load_preset_catalog(manifest, repo=td_p)
        assert len(specs) == 1
        assert specs[0].params == {"temperature": 0.55, "top_n_sigma": 2.0}, specs[0].params
        assert specs[0].system_media == [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
        ], specs[0].system_media

        remote: list[dict] = [
            {
                "id": "p-steer",
                "name": "steer-preset",
                "system_prompt": "Old body",
                "params": {"temperature": 0.9},
            }
        ]
        ops: list[tuple[str, str, dict | None]] = []
        client = _mock_client(remote, ops)

        # Default (no --sync-params): omits params
        shp.execute_sync("http://127.0.0.1:8000", specs, apply=True, overwrite=True, client=client, repo=td_p)
        put1 = [b for m, _, b in ops if m == "PUT"][0]
        assert "params" not in put1["body"], put1
        assert remote[0]["params"] == {"temperature": 0.9}

        # With --sync-params: updates remote params from manifest (never forwarding retired steering)
        ops.clear()
        shp.execute_sync(
            "http://127.0.0.1:8000",
            specs,
            apply=True,
            overwrite=True,
            sync_params=True,
            client=client,
            repo=td_p,
        )
        put2 = [b for m, _, b in ops if m == "PUT"][0]
        assert put2["body"]["params"] == {"temperature": 0.55, "top_n_sigma": 2.0}, put2
        assert put2["req_id"], "X-Request-ID attached on PUT"
        assert remote[0]["params"] == {"temperature": 0.55, "top_n_sigma": 2.0}

        # --sync-params and --reset-params must be mutually exclusive
        try:
            shp.main(["--sync-params", "--reset-params", "--list"])
            raise AssertionError("expected SystemExit for mutually exclusive --sync-params/--reset-params")
        except SystemExit as exc:
            assert exc.code == 2

    return "retired steering stripping, PresetSpec params+system_media, --sync-params, & X-Request-ID verified"


def check_three_way_sync_and_pull() -> str:
    import heylook_presets as hp

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_dir = td_p / "prompts"
        p_dir.mkdir(parents=True)
        plain_fp = p_dir / "plain.md"
        fenced_fp = p_dir / "fenced.md"
        empty_fp = p_dir / "empty_override.md"
        plain_fp.write_text("Plain prompt v1.\n", encoding="utf-8")
        fenced_fp.write_text("Intro\n```text\nFenced v1.\n```\n", encoding="utf-8")
        empty_fp.write_text("Empty override canonical v1.\n", encoding="utf-8")
        specs = [
            shp.PresetSpec(name="demo-plain", group="demo", rel_path="prompts/plain.md", description="Plain"),
            shp.PresetSpec(
                name="demo-fenced",
                group="demo",
                rel_path="prompts/fenced.md",
                description="Fenced",
                fenced_block_index=0,
            ),
            shp.PresetSpec(
                name="demo-empty",
                group="demo",
                rel_path="prompts/empty_override.md",
                description="Empty remote",
            ),
        ]
        state_fp = td_p / "sync_state.json"
        remote: list[dict] = [
            {"id": "p-empty", "name": "demo-empty", "system_prompt": "", "params": {}},
        ]
        ops: list[tuple[str, str, dict | None]] = []
        client = _mock_client(remote, ops)
        base = "http://127.0.0.1:8080"

        # 1. Missing -> create (plain & fenced); remote_empty -> keep_remote with seeded_sha256 == ""
        a1 = hp.execute_sync(base, specs, apply=True, state_path=state_fp, client=client, repo=td_p)
        by1 = {a.spec.name: a for a in a1}
        assert by1["demo-plain"].action == "create" and by1["demo-plain"].status == "missing"
        assert by1["demo-fenced"].action == "create"
        assert by1["demo-empty"].action == "keep_remote" and by1["demo-empty"].status == "remote_empty"
        store = hp.PresetSyncStateStore(state_fp)
        assert store.get(base, "demo-plain").seeded_sha256 == _hc.system_prompt_sha256("Plain prompt v1.")
        assert store.get(base, "demo-empty").seeded_sha256 == ""

        # 2. Idempotent re-sync -> in_sync / unchanged
        ops.clear()
        a2 = hp.execute_sync(base, specs, apply=True, state_path=state_fp, client=client, repo=td_p)
        assert {a.spec.name: a.action for a in a2} == {
            "demo-plain": "unchanged",
            "demo-fenced": "unchanged",
            "demo-empty": "keep_remote",
        }
        assert [m for m, _, _ in ops] == ["GET"]

        # 3. local_ahead -> auto update; --no-auto-update -> keep_remote
        plain_fp.write_text("Plain prompt v2.\n", encoding="utf-8")
        no_auto = hp.execute_sync(
            base, specs, apply=False, auto_update=False, state_path=state_fp, client=client, repo=td_p
        )
        by_na = {a.spec.name: a for a in no_auto}
        assert by_na["demo-plain"].status == "local_ahead" and by_na["demo-plain"].action == "keep_remote"

        auto_up = hp.execute_sync(
            base, specs, apply=True, auto_update=True, state_path=state_fp, client=client, repo=td_p
        )
        by_au = {a.spec.name: a for a in auto_up}
        assert by_au["demo-plain"].action == "update"
        assert next(r for r in remote if r["name"] == "demo-plain")["system_prompt"] == "Plain prompt v2."

        # 4. remote_ahead -> keep_remote by default; --pull updates non-fenced local & skips fenced
        next(r for r in remote if r["name"] == "demo-plain")["system_prompt"] = "Remote edited plain v3."
        next(r for r in remote if r["name"] == "demo-fenced")["system_prompt"] = "Remote edited fenced."
        keep_r = hp.execute_sync(base, specs, apply=False, state_path=state_fp, client=client, repo=td_p)
        by_kr = {a.spec.name: a for a in keep_r}
        assert by_kr["demo-plain"].status == "remote_ahead" and by_kr["demo-plain"].action == "keep_remote"

        pulled = hp.execute_sync(base, specs, apply=True, pull=True, state_path=state_fp, client=client, repo=td_p)
        by_pull = {a.spec.name: a for a in pulled}
        assert by_pull["demo-plain"].action == "pull"
        assert by_pull["demo-fenced"].action == "skip_pull_fenced"
        assert plain_fp.read_text(encoding="utf-8").strip() == "Remote edited plain v3."
        assert "Fenced v1." in fenced_fp.read_text(encoding="utf-8")

        # 5. conflict -> both changed; preserved unless --overwrite
        plain_fp.write_text("Local divergent v4.\n", encoding="utf-8")
        next(r for r in remote if r["name"] == "demo-plain")["system_prompt"] = "Remote divergent v4."
        conf = hp.execute_sync(base, specs, apply=True, state_path=state_fp, client=client, repo=td_p)
        by_c = {a.spec.name: a for a in conf}
        assert by_c["demo-plain"].status == "conflict" and by_c["demo-plain"].action == "conflict"
        assert plain_fp.read_text(encoding="utf-8").strip() == "Local divergent v4."
        assert next(r for r in remote if r["name"] == "demo-plain")["system_prompt"] == "Remote divergent v4."

        ov = hp.execute_sync(base, specs, apply=True, overwrite=True, state_path=state_fp, client=client, repo=td_p)
        assert next(a for a in ov if a.spec.name == "demo-plain").action == "update"
        assert next(r for r in remote if r["name"] == "demo-plain")["system_prompt"] == "Local divergent v4."

        # 6. CLI mutually exclusive validations: --pull + --insert-md and --pull + --overwrite
        try:
            shp.main(["--pull", "--overwrite", "--list"])
            raise AssertionError("expected SystemExit for --pull + --overwrite")
        except SystemExit as exc:
            assert exc.code == 2
        try:
            shp.main(["--pull", "--insert-md", str(plain_fp), "--list"])
            raise AssertionError("expected SystemExit for --pull + --insert-md")
        except SystemExit as exc:
            assert exc.code == 2

    return "3-way sync state machine (create, local_ahead auto-update, remote_ahead + --pull, conflict, remote_empty, fenced skip)"


def check_409_rename_and_security() -> str:
    import os
    from unittest import mock
    import heylook_presets as hp

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_dir = td_p / "prompts"
        p_dir.mkdir(parents=True)
        (p_dir / "edit.md").write_text("Canonical edit v1.\n", encoding="utf-8")
        (p_dir / "conflict.md").write_text("Canonical conflict local.\n", encoding="utf-8")
        spec_edit = shp.PresetSpec(name="h3-image-edit", group="image", rel_path="prompts/edit.md", description="Edit")
        spec_conf = shp.PresetSpec(name="h3-conflict", group="image", rel_path="prompts/conflict.md", description="Conf")

        # 1. HTTP 409 race reconciliation (same -> adopted_existing; different -> conflict_409 with empty seed)
        remote_409: list[dict] = []
        race_remote_rows = {
            "h3app_image_edit": {"id": "race-edit", "name": "h3app_image_edit", "system_prompt": "Canonical edit v1.", "params": {}},
            "h3app_conflict": {"id": "race-conf", "name": "h3app_conflict", "system_prompt": "Remote different prompt.", "params": {}},
        }

        def _race_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if request.method == "GET" and path == "/v1/presets":
                return httpx.Response(200, json={"presets": remote_409})
            if request.method == "POST" and path == "/v1/presets":
                body = json.loads(request.content.decode("utf-8"))
                row = race_remote_rows[body["name"]]
                if row not in remote_409:
                    remote_409.append(row)
                return httpx.Response(409, json={"detail": "duplicate name"})
            if request.method == "PUT" and path.startswith("/v1/presets/"):
                pid = path.rsplit("/", 1)[-1]
                body = json.loads(request.content.decode("utf-8"))
                for row in remote_409:
                    if row["id"] == pid:
                        row["name"] = body["name"]
                        row["system_prompt"] = body["system_prompt"]
                        return httpx.Response(200, json=row)
            return httpx.Response(404, json={"detail": "not found"})

        race_client = httpx.Client(transport=httpx.MockTransport(_race_handler), trust_env=False)
        state_fp = td_p / "race_state.json"
        base = "http://127.0.0.1:8080"
        a_409 = hp.execute_sync(
            base,
            [spec_edit, spec_conf],
            apply=True,
            prefix="h3app_",
            state_path=state_fp,
            client=race_client,
            repo=td_p,
        )
        by_409 = {a.spec.name: a for a in a_409}
        assert by_409["h3-image-edit"].action == "adopted_existing" and by_409["h3-image-edit"].remote_id == "race-edit"
        assert by_409["h3-conflict"].action == "conflict_409" and by_409["h3-conflict"].remote_id == "race-conf"
        store = hp.PresetSyncStateStore(state_fp)
        assert store.get(base, "h3-image-edit", prefix="h3app_").seeded_sha256 == _hc.system_prompt_sha256("Canonical edit v1.")
        assert store.get(base, "h3-conflict", prefix="h3app_").seeded_sha256 == ""

        # 2. Rename survival across plan_sync, try_inherit_heylook_preset, expand_heylook_preset, & build_canonical_presets_map
        remote_409[0]["name"] = "My Custom Edit Preset"
        ops_r: list[tuple[str, str, dict | None]] = []
        r_client = _mock_client(remote_409, ops_r)
        (p_dir / "edit.md").write_text("Canonical edit v2.\n", encoding="utf-8")
        a_ren = hp.execute_sync(
            base, [spec_edit], apply=True, prefix="h3app_", state_path=state_fp, client=r_client, repo=td_p
        )
        assert a_ren[0].action == "update" and a_ren[0].renamed is True and a_ren[0].remote_name == "My Custom Edit Preset"
        assert remote_409[0]["name"] == "My Custom Edit Preset" and remote_409[0]["system_prompt"] == "Canonical edit v2."

        model_row = {"id": "qwen-mock", "capabilities": ["chat"], "engine": {"thinking": {"depth": None}}}
        inh_fields, inh_name = _hc.try_inherit_heylook_preset(
            r_client, base, "h3-image-edit", model_row, prefix="h3app_", state_path=state_fp
        )
        assert inh_name == "My Custom Edit Preset" and inh_fields == {"system": "Canonical edit v2."}, (inh_name, inh_fields)

        for lookup_key in ("h3-image-edit", "h3app_image_edit", "My Custom Edit Preset"):
            exp = _hc.expand_heylook_preset(r_client, base, lookup_key, model_row, state_path=state_fp)
            assert exp == {"system": "Canonical edit v2."}, (lookup_key, exp)

        with mock.patch.dict(os.environ, {"H3_HEYLOOK_PRESET_PREFIX": "h3app_"}):
            canon = hp.build_canonical_presets_map(
                base, {"reachable": True, "presets": remote_409}, state_path=state_fp
            )
            assert canon.get("edit", {}).get("id") == "race-edit", canon

        # 3. Origin-pinned auth & IP scrubbing in sync_presets_against_server
        captured_headers: list[dict[str, str]] = []

        with mock.patch.dict(
            os.environ,
            {"H3_HEYLOOK_URL": "http://10.99.88.77:8080", "HEYLOOK_API_KEY": "secret-local-key"},
        ), mock.patch.object(_hc, "make_heylook_client", side_effect=lambda base, **kw: (
            captured_headers.append({"allow_key": str(bool(kw.get("allow_key")))}),
            httpx.Client(transport=httpx.MockTransport(lambda req: (
                captured_headers.append(dict(req.headers)),
                httpx.Response(200, json={"presets": []}) if "198.51.100.77" in str(req.url) else (_ for _ in ()).throw(httpx.ConnectError(f"down at {req.url}"))
            )[-1]), trust_env=False)
        )[-1]):
            res_untrusted = hp.sync_presets_against_server(
                base_url="http://198.51.100.77:8080",
                catalog=(spec_edit,),
                state_path=state_fp,
                apply=False,
                repo=td_p,
            )
            assert res_untrusted["reachable"] is True
            assert captured_headers[0]["allow_key"] == "False"
            assert "x-api-key" not in {k.lower() for k in captured_headers[1]}

            res_scrubbed = hp.sync_presets_against_server(
                base_url="",
                catalog=(spec_edit,),
                state_path=state_fp,
                apply=False,
                repo=td_p,
            )
            assert res_scrubbed["reachable"] is False
            assert "10.99.88.77" not in res_scrubbed["error"], res_scrubbed["error"]
            assert "<configured-host>" in res_scrubbed["error"], res_scrubbed["error"]

    return "HTTP 409 reconciliation, rename survival across all lookups, origin-pinned auth, & LAN IP scrubbing verified"


def check_track1_server_sync_and_external_key() -> str:
    import heylook_presets as hp

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_dir = td_p / "prompts"
        p_dir.mkdir(parents=True)
        addon_fp = p_dir / "addon.md"
        base_fp = p_dir / "base.md"
        addon_fp.write_text("@extend:append\nPreserve crisp rain bokeh.\n", encoding="utf-8")
        base_fp.write_text("Base image prompt.\n", encoding="utf-8")
        specs = [
            shp.PresetSpec(name="h3-demo-addon", group="demo", rel_path="prompts/addon.md", description="Addon"),
            shp.PresetSpec(name="h3-image-edit", group="image", rel_path="prompts/base.md", description="Base"),
        ]
        seen_payloads: list[dict] = []

        def _t1_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/v1/presets/sync":
                body = json.loads(request.content.decode("utf-8"))
                seen_payloads.append(body)
                acts = []
                for p in body["presets"]:
                    if p["external_key"] == "h3:h3-demo-addon":
                        acts.append(
                            {
                                "external_key": p["external_key"],
                                "name": "Renamed Addon",
                                "preset_id": "t1-addon",
                                "action": "skip_existing",
                                "prompt_changed": True,
                                "prompt_sha256": _hc.system_prompt_sha256("Preserve crisp rain bokeh & fog."),
                                "seeded_sha256": _hc.system_prompt_sha256("Preserve crisp rain bokeh."),
                                "remote_system_prompt": "Preserve crisp rain bokeh & fog.",
                                "param_diffs": [],
                                "prompt_diff": "",
                            }
                        )
                    else:
                        acts.append(
                            {
                                "external_key": p["external_key"],
                                "name": p["name"],
                                "preset_id": None if body["mode"] == "dry_run" else "t1-edit",
                                "action": "create",
                                "prompt_changed": True,
                                "prompt_sha256": _hc.system_prompt_sha256(p["system_prompt"]),
                                "seeded_sha256": None,
                                "remote_system_prompt": None,
                                "param_diffs": [],
                                "prompt_diff": "",
                            }
                        )
                return httpx.Response(200, json={"mode": body["mode"], "counts": {"total": len(acts)}, "actions": acts})
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(_t1_handler), trust_env=False)
        base = "http://127.0.0.1:8080"
        state_fp = td_p / "state.json"

        # 1. execute_sync(prefer_server_sync=True) posts Track 1 payload with prompt_mode & external_key
        acts_apply = hp.execute_sync(
            base,
            specs,
            apply=True,
            reset_params=True,
            state_path=state_fp,
            client=client,
            repo=td_p,
            prefer_server_sync=True,
        )
        by_a = {a.spec.name: a for a in acts_apply}
        assert by_a["h3-image-edit"].action == "create"
        assert by_a["h3-demo-addon"].action == "keep_remote" and by_a["h3-demo-addon"].renamed is True
        sent0 = {p["external_key"]: p for p in seen_payloads[0]["presets"]}
        assert sent0["h3:h3-demo-addon"]["prompt_mode"] == "append"
        assert sent0["h3:h3-demo-addon"]["system_prompt"] == "Preserve crisp rain bokeh."
        assert sent0["h3:h3-demo-addon"]["params"] == {}

        # 2. pull=True sends mode="dry_run", preserves @extend:append locally, never marks missing as create
        res_pull = hp.sync_via_server_endpoint(
            client, base, specs, apply=True, pull=True, repo=td_p, state=hp.PresetSyncStateStore(state_fp)
        )
        assert res_pull is not None and seen_payloads[1]["mode"] == "dry_run"
        by_p = {r["spec_name"]: r for r in res_pull["presets"]}
        assert by_p["h3-demo-addon"]["outcome"] == "pulled"
        assert by_p["h3-image-edit"]["outcome"] == "skip_existing"
        assert addon_fp.read_text(encoding="utf-8").strip() == "@extend:append\nPreserve crisp rain bokeh & fog."

        # 3. build_canonical_presets_map matches renamed preset by external_key without state file
        canon = hp.build_canonical_presets_map(
            base,
            {
                "reachable": True,
                "presets": [
                    {
                        "id": "t1-edit",
                        "external_key": "h3:h3-image-edit",
                        "name": "Owner Renamed Image Edit",
                        "system_prompt": "Base image prompt.",
                    }
                ],
            },
            state_path=None,
        )
        assert canon.get("edit", {}).get("name") == "Owner Renamed Image Edit", canon

        # 4. All 22 PRESET_CATALOG specs carry lowercase tags (h3-video-sections & aspect-ratio)
        cat_by_name = {s.name: s for s in shp.PRESET_CATALOG}
        assert len(cat_by_name) == 22
        for nm, s in cat_by_name.items():
            assert s.tags and all(t == t.lower() and t.strip() == t for t in s.tags), (nm, s.tags)
        for v_nm in ("h3-video-t2va", "h3-video-i2va", "h3-video-fl2va", "h3-video-l2va", "h3-video-ref2va"):
            assert "h3-video-sections" in cat_by_name[v_nm].tags, (v_nm, cat_by_name[v_nm].tags)
        for ar_nm in ("h3-image-t2i-ar", "h3-image-t2i-design-ar", "h3-image-edit-ar"):
            assert "aspect-ratio" in cat_by_name[ar_nm].tags, (ar_nm, cat_by_name[ar_nm].tags)

        # 5. sync_via_server_endpoint gates sending `tags` on server_version >= 2.0.458
        tagged_specs = [
            shp.PresetSpec(
                name="h3-image-t2i-ar",
                group="image",
                rel_path="prompts/base.md",
                description="T2I AR",
                tags=("h3-image", "t2i", "aspect-ratio"),
            )
        ]
        gate_payloads: list[dict] = []
        ver_box = ["2.0.457"]

        def _gate_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == "/v1/capabilities":
                if ver_box[0] == "missing":
                    return httpx.Response(404)
                return httpx.Response(200, json={"server_version": ver_box[0]})
            if request.method == "POST" and request.url.path == "/v1/presets/sync":
                body = json.loads(request.content.decode("utf-8"))
                gate_payloads.append(body)
                acts = [
                    {
                        "external_key": p["external_key"],
                        "name": p["name"],
                        "preset_id": "t1-ar",
                        "action": "create",
                        "prompt_changed": True,
                        "prompt_sha256": _hc.system_prompt_sha256(p["system_prompt"]),
                    }
                    for p in body["presets"]
                ]
                return httpx.Response(200, json={"mode": body["mode"], "counts": {"total": 1}, "actions": acts})
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_gate_handler), trust_env=False) as gcli:
            hp.sync_via_server_endpoint(gcli, base, tagged_specs, apply=False, repo=td_p)
            ver_box[0] = "missing"
            hp.sync_via_server_endpoint(gcli, base, tagged_specs, apply=False, repo=td_p)
            ver_box[0] = "2.0.464"
            hp.sync_via_server_endpoint(gcli, base, tagged_specs, apply=False, repo=td_p)

        assert "tags" not in gate_payloads[0]["presets"][0], gate_payloads[0]
        assert "tags" not in gate_payloads[1]["presets"][0], gate_payloads[1]
        assert gate_payloads[2]["presets"][0].get("tags") == ["h3-image", "t2i", "aspect-ratio"], gate_payloads[2]

        # 6. Legacy CRUD apply_sync includes external_key, prompt_mode, and tags on POST & PUT (HL-13)
        crud_posts: list[dict] = []
        crud_puts: list[dict] = []

        def _crud_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/v1/presets":
                b = json.loads(request.content.decode("utf-8"))
                crud_posts.append(b)
                return httpx.Response(201, json={"id": "c-1", "name": b["name"]})
            if request.method == "PUT" and request.url.path.startswith("/v1/presets/"):
                b = json.loads(request.content.decode("utf-8"))
                crud_puts.append(b)
                return httpx.Response(200, json={"id": "u-1", "name": b["name"]})
            return httpx.Response(404)

        crud_specs = [
            shp.PresetSpec(
                name="h3-demo-addon",
                group="demo",
                rel_path="prompts/addon.md",
                description="Addon",
                tags=("addon", "photo"),
            ),
            shp.PresetSpec(
                name="h3-image-edit",
                group="image",
                rel_path="prompts/base.md",
                description="Base",
                tags=("h3-image",),
            ),
        ]
        crud_acts = hp.plan_sync(
            crud_specs,
            [{"id": "u-1", "name": "h3-image-edit", "system_prompt": "Old prompt.", "params": {}}],
            overwrite=True,
            repo=td_p,
        )
        with httpx.Client(transport=httpx.MockTransport(_crud_handler), trust_env=False) as ccli:
            hp.apply_sync(ccli, base, crud_acts, repo=td_p)
        assert len(crud_posts) == 1 and crud_posts[0]["external_key"] == "h3:h3-demo-addon"
        assert crud_posts[0]["prompt_mode"] == "append" and crud_posts[0]["tags"] == ["addon", "photo"]
        assert len(crud_puts) == 1 and crud_puts[0]["external_key"] == "h3:h3-image-edit"
        assert crud_puts[0]["prompt_mode"] == "replace" and crud_puts[0]["tags"] == ["h3-image"]

    return "Track 1 POST /v1/presets/sync, tags gating, prompt_mode, pull safety, legacy CRUD metadata, & external_key canonical mapping verified"


def main() -> int:
    case("catalog_and_fenced_blocks", check_catalog_and_fenced_blocks)
    case("exact_matching_and_param_preservation", check_exact_matching_and_param_preservation)
    case("prefix_and_idempotency", check_prefix_and_idempotency)
    case("access_gate_auth_forwarding", check_access_gate_auth_forwarding)
    case("downstream_auto_preset_inheritance", check_downstream_auto_preset_inheritance)
    case("insert_md_option", check_insert_md_option)
    case("steering_params_and_sync_params", check_steering_params_and_sync_params)
    case("three_way_sync_and_pull", check_three_way_sync_and_pull)
    case("http_409_rename_and_security", check_409_rename_and_security)
    case("track1_server_sync_and_external_key", check_track1_server_sync_and_external_key)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())
