import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    attachSyncPresetsButton,
    findPresetEntry,
    findWidget,
    isAcceptedReasoningEffort,
    isExtendOverlayPreset,
    isExtendOverlayPrompt,
    isKnownCatalogPrompt,
    resolveActiveModelRow,
    resolveCanonicalPrompt,
    syncDepthWidget,
    updateConceptCombo,
    upgradeToCombo,
    withSuppressedAutofill,
} from "./h3_heylook_shared.js";

// Live catalog & autofill for MiniMaxH3ImagePromptExpander:
// - Fetches local system prompts plus live heylook /v1/models, /v1/system/metrics, and /v1/presets
//   through ComfyUI's same-origin /h3_image/expander_catalog route (heylook serves no CORS headers).
// - Upgrades 'model' and 'preset' to dropdowns with "" first so unpinned auto-selection stays default.
// - Populates the editable 'custom_system_prompt' box and sampler widgets whenever the user selects
//   a mode, preset, or model (or clicks the populate button), without clobbering saved workflow edits.

const NODE_ID = "MiniMaxH3ImagePromptExpander";
const ROUTE = "/h3_image/expander_catalog";
const DEBOUNCE_MS = 400;

const SAMPLER_NUMERIC_KEYS = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "max_tokens",
    "repetition_penalty",
    "presence_penalty",
];

function hasWiredImages(node) {
    if (!Array.isArray(node.inputs)) return false;
    return node.inputs.some(
        (inp) => inp && typeof inp.name === "string" && inp.name.startsWith("images.") && inp.link != null,
    );
}

function appendAspectRatioFooter(text, hasImages, footers, tags = null) {
    const clean = (text || "").trim();
    const normTags = Array.isArray(tags)
        ? tags.map((t) => String(t || "").trim().toLowerCase()).filter(Boolean)
        : [];
    if (normTags.length > 0) {
        if (normTags.includes("aspect-ratio")) return clean;
    } else if (clean.toLowerCase().includes("aspect_ratio:")) {
        return clean;
    }
    const footer = (hasImages ? footers?.edit : footers?.t2i) || "";
    if (!footer) return clean;
    return clean ? `${clean}\n\n${footer}` : footer;
}

function applySamplerFields(node, catalog, { resetThinking = false } = {}) {
    const modelRow = resolveActiveModelRow(node, catalog, hasWiredImages(node));
    const presetVal = findWidget(node, "preset")?.value || "";
    const presetEntry = findPresetEntry(presetVal, catalog);

    syncDepthWidget(node, modelRow);

    const defaults = modelRow?.sampler_defaults || {};
    const params = presetEntry?.params || {};
    const merged = { ...defaults, ...params };

    withSuppressedAutofill(node, () => {
        for (const key of SAMPLER_NUMERIC_KEYS) {
            if (merged[key] === undefined || merged[key] === null) continue;
            const w = findWidget(node, key);
            if (w) w.value = merged[key];
        }
        const effortW = findWidget(node, "reasoning_effort");
        if (effortW) {
            const rawEffort = typeof params.reasoning_effort === "string" ? params.reasoning_effort : "";
            effortW.value = isAcceptedReasoningEffort(rawEffort, modelRow, effortW) ? rawEffort : "";
        }
        const thinkW = findWidget(node, "thinking");
        if (thinkW) {
            if (typeof params.enable_thinking === "boolean") {
                thinkW.value = params.enable_thinking ? "on" : "off";
            } else if (resetThinking) {
                thinkW.value = "model default";
            }
        }
    });
    node.setDirtyCanvas(true, true);
}

function applySystemPromptForSelection(node, catalog, { forceAuto = false } = {}) {
    if (!catalog) return;
    const modeW = findWidget(node, "mode");
    const sysW = findWidget(node, "custom_system_prompt");
    const presetW = findWidget(node, "preset");
    if (!modeW || !sysW) return;

    const mode = modeW.value;
    const hasImages = hasWiredImages(node);
    const localPrompts = catalog.local_prompts || {};

    let nextText = null;
    const curEntry = findPresetEntry(presetW?.value, catalog);
    const curIsExtend = Boolean(curEntry?.system_prompt && isExtendOverlayPreset(curEntry));
    const isAutoPrompt = Boolean(
        sysW.value &&
        (
            sysW.value === node.__h3LastAutoPrompt ||
            isKnownCatalogPrompt(sysW.value, catalog) ||
            isExtendOverlayPrompt(sysW.value)
        ),
    );

    if (curIsExtend && (mode === "heylook preset" || mode === "heylook preset + aspect_ratio")) {
        withSuppressedAutofill(node, () => {
            modeW.value = "auto";
        });
        if (!sysW.value || isAutoPrompt) {
            nextText = "";
        }
    } else if (Object.prototype.hasOwnProperty.call(localPrompts, mode)) {
        nextText = curIsExtend ? "" : resolveCanonicalPrompt(mode, catalog);
    } else if (mode === "auto") {
        if (forceAuto && !curIsExtend) {
            nextText = resolveCanonicalPrompt(hasImages ? "edit + aspect_ratio" : "t2i + aspect_ratio", catalog) || "";
        } else if (isAutoPrompt) {
            nextText = "";
        }
    } else if (mode === "heylook preset" || mode === "heylook preset + aspect_ratio") {
        const entry = curEntry;
        if (entry) {
            nextText = curIsExtend
                ? ""
                : mode === "heylook preset + aspect_ratio"
                  ? appendAspectRatioFooter(entry.system_prompt, hasImages, catalog.aspect_ratio_footers, entry.tags)
                  : (entry.system_prompt || "").trim();
        }
    } else if (mode === "custom" && forceAuto && presetW?.value) {
        const entry = curEntry;
        if (entry?.system_prompt && !curIsExtend) {
            nextText = entry.system_prompt.trim();
        }
    }

    if (nextText !== null) {
        withSuppressedAutofill(node, () => {
            sysW.value = nextText;
            node.__h3LastAutoPrompt = nextText;
        });
        node.setDirtyCanvas(true, true);
    }
}

async function fetchCatalog(node) {
    if (node.__h3Removed) return null;
    if (node.__h3FetchAbort) {
        node.__h3FetchAbort.abort();
    }
    const controller = new AbortController();
    node.__h3FetchAbort = controller;

    const baseUrl = (findWidget(node, "base_url")?.value || "").trim();
    const url = `${ROUTE}?base_url=${encodeURIComponent(baseUrl)}`;
    try {
        const resp = await api.fetchApi(url, { signal: controller.signal });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        if (node.__h3Removed) return null;
        node.__h3Catalog = data;
        return data;
    } catch (err) {
        if (err?.name !== "AbortError") {
            console.warn(`[${NODE_ID}] catalog fetch failed:`, err);
        }
        return node.__h3Catalog || null;
    }
}

async function refreshDropdowns(node, handlers) {
    const catalog = await fetchCatalog(node);
    if (!catalog || node.__h3Removed) return null;
    updateConceptCombo(node, catalog.concepts);
    if (catalog.heylook?.reachable) {
        const modelIds = (catalog.heylook.models || []).map((m) => m.id);
        const presetNames = (catalog.heylook.presets || []).map((p) => p.name || p.id);
        upgradeToCombo(node, "model", modelIds, handlers.onModelChange);
        upgradeToCombo(node, "preset", presetNames, handlers.onPresetChange);
        syncDepthWidget(node, resolveActiveModelRow(node, catalog, hasWiredImages(node)));
    }
    return catalog;
}

app.registerExtension({
    name: "h3_explorations.heylook_prompt_expander",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            return withSuppressedAutofill(this, () =>
                origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined,
            );
        };

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const ret = origOnConnectionsChange ? origOnConnectionsChange.apply(this, arguments) : undefined;
            if (!this.__h3SuppressAutofill && this.__h3Catalog && !this.__h3Removed) {
                applySystemPromptForSelection(this, this.__h3Catalog, { forceAuto: false });
                syncDepthWidget(this, resolveActiveModelRow(this, this.__h3Catalog, hasWiredImages(this)));
                if (findWidget(this, "sampler_mode")?.value !== "custom") {
                    applySamplerFields(this, this.__h3Catalog);
                }
            }
            return ret;
        };

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            const node = this;

            const labels = {
                custom_system_prompt: "system_prompt  ·  editable",
                preset: "preset  ·  heylook /v1/presets",
            };
            for (const w of node.widgets || []) {
                if (labels[w.name]) w.label = labels[w.name];
            }

            const handlers = {
                onModeChange: async () => {
                    const catalog = node.__h3Catalog || (await refreshDropdowns(node, handlers));
                    if (!catalog || node.__h3Removed) return;
                    applySystemPromptForSelection(node, catalog, { forceAuto: false });
                    const modeVal = findWidget(node, "mode")?.value;
                    if (
                        (modeVal === "heylook preset" || modeVal === "heylook preset + aspect_ratio") &&
                        findWidget(node, "sampler_mode")?.value !== "custom"
                    ) {
                        applySamplerFields(node, catalog);
                    }
                },
                onPresetChange: async (presetVal) => {
                    const catalog = node.__h3Catalog || (await refreshDropdowns(node, handlers));
                    if (!catalog || node.__h3Removed) return;
                    const trimmed = (presetVal || "").trim();
                    if (!trimmed) {
                        const modeW = findWidget(node, "mode");
                        if (modeW && (modeW.value === "heylook preset" || modeW.value === "heylook preset + aspect_ratio")) {
                            withSuppressedAutofill(node, () => {
                                modeW.value = "auto";
                            });
                        }
                        const smW = findWidget(node, "sampler_mode");
                        if (smW && smW.value !== "heylook / preset default") {
                            withSuppressedAutofill(node, () => {
                                smW.value = "heylook / preset default";
                            });
                        }
                        const sysW = findWidget(node, "custom_system_prompt");
                        if (
                            sysW &&
                            sysW.value &&
                            (
                                sysW.value === node.__h3LastAutoPrompt ||
                                isKnownCatalogPrompt(sysW.value, catalog) ||
                                isExtendOverlayPrompt(sysW.value)
                            )
                        ) {
                            withSuppressedAutofill(node, () => {
                                sysW.value = "";
                                node.__h3LastAutoPrompt = "";
                            });
                        }
                        applySystemPromptForSelection(node, catalog, { forceAuto: false });
                        applySamplerFields(node, catalog, { resetThinking: true });
                        return;
                    }
                    const hasImages = hasWiredImages(node);
                    const entry = findPresetEntry(trimmed, catalog);
                    if (entry?.system_prompt && isExtendOverlayPreset(entry)) {
                        const modeW = findWidget(node, "mode");
                        if (modeW && (modeW.value === "heylook preset" || modeW.value === "heylook preset + aspect_ratio")) {
                            withSuppressedAutofill(node, () => {
                                modeW.value = "auto";
                            });
                        }
                        const sysW = findWidget(node, "custom_system_prompt");
                        if (
                            sysW &&
                            (
                                !sysW.value ||
                                sysW.value === node.__h3LastAutoPrompt ||
                                isKnownCatalogPrompt(sysW.value, catalog) ||
                                isExtendOverlayPrompt(sysW.value)
                            )
                        ) {
                            withSuppressedAutofill(node, () => {
                                sysW.value = "";
                                node.__h3LastAutoPrompt = "";
                            });
                        }
                    } else if (entry?.system_prompt) {
                        const modeW = findWidget(node, "mode");
                        if (modeW && modeW.value === "auto") {
                            withSuppressedAutofill(node, () => {
                                modeW.value = "heylook preset + aspect_ratio";
                            });
                        }
                        const activeMode = modeW?.value || "custom";
                        const sysW = findWidget(node, "custom_system_prompt");
                        if (sysW) {
                            const filled =
                                activeMode === "heylook preset + aspect_ratio"
                                    ? appendAspectRatioFooter(
                                          entry.system_prompt,
                                          hasImages,
                                          catalog.aspect_ratio_footers,
                                          entry.tags,
                                      )
                                    : entry.system_prompt.trim();
                            withSuppressedAutofill(node, () => {
                                sysW.value = filled;
                                node.__h3LastAutoPrompt = filled;
                            });
                        }
                    }
                    // Keep sampler_mode on 'heylook / preset default' so Heylook owns the cascade.
                    if (findWidget(node, "sampler_mode")?.value !== "custom") {
                        applySamplerFields(node, catalog, { resetThinking: true });
                    }
                },
                onModelChange: async () => {
                    const catalog = node.__h3Catalog || (await refreshDropdowns(node, handlers));
                    if (!catalog || node.__h3Removed) return;
                    const modelRow = resolveActiveModelRow(node, catalog, hasWiredImages(node));
                    syncDepthWidget(node, modelRow);
                    if (findWidget(node, "sampler_mode")?.value !== "custom") {
                        applySamplerFields(node, catalog);
                    }
                },
            };

            const wrapWidget = (name, fn) => {
                const w = findWidget(node, name);
                if (!w) return;
                const orig = w.callback;
                w.callback = function (val) {
                    if (orig) orig.apply(this, arguments);
                    if (!node.__h3SuppressAutofill) fn(val);
                };
            };

            wrapWidget("mode", handlers.onModeChange);
            wrapWidget("preset", handlers.onPresetChange);
            wrapWidget("model", handlers.onModelChange);

            let urlTimer = null;
            wrapWidget("base_url", () => {
                clearTimeout(urlTimer);
                urlTimer = setTimeout(() => {
                    refreshDropdowns(node, handlers);
                }, DEBOUNCE_MS);
            });

            // Editing reasoning_effort alone stays on 'heylook / preset default' so numeric sampler cascade stays owned by heylook.
            for (const key of SAMPLER_NUMERIC_KEYS) {
                wrapWidget(key, () => {
                    const smW = findWidget(node, "sampler_mode");
                    if (smW && smW.value !== "custom") {
                        withSuppressedAutofill(node, () => {
                            smW.value = "custom";
                        });
                        node.setDirtyCanvas(true, true);
                    }
                });
            }

            const btn = node.addWidget(
                "button",
                "populate_from_source",
                "↻ Populate prompt & sampler from mode / heylook",
                async () => {
                    const catalog = await refreshDropdowns(node, handlers);
                    if (!catalog || node.__h3Removed) return;
                    applySystemPromptForSelection(node, catalog, { forceAuto: true });
                    applySamplerFields(node, catalog, { resetThinking: true });
                },
            );
            btn.serialize = false;

            const clearSyncTimer = attachSyncPresetsButton(node, {
                api,
                app,
                onSynced: () => refreshDropdowns(node, handlers),
            });

            const origOnRemoved = node.onRemoved;
            node.onRemoved = function () {
                node.__h3Removed = true;
                clearTimeout(urlTimer);
                clearSyncTimer();
                if (node.__h3FetchAbort) node.__h3FetchAbort.abort();
                return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
            };

            setTimeout(() => {
                if (!node.__h3Removed) refreshDropdowns(node, handlers);
            }, 0);

            return ret;
        };
    },
});
