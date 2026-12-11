import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    attachSyncPresetsButton,
    findPresetEntry,
    findWidget,
    resolveActiveModelRow,
    syncDepthWidget,
    updateConceptCombo,
    upgradeToCombo,
    withSuppressedAutofill,
} from "./h3_heylook_shared.js";

const NODE_IDS = new Set(["MiniMaxH3AutoEditPrompt", "MiniMaxH3PromptExpander"]);
const ROUTE = "/h3_auto_edit/catalog";

function applyModelAndPresetHints(
    node,
    catalog,
    { initialRefresh = false, resetPresetDefaults = false } = {},
) {
    if (!catalog?.heylook?.reachable || node.__h3Removed) return;
    const modelRow = resolveActiveModelRow(node, catalog, false);
    const presetVal = findWidget(node, "preset")?.value || "";
    const presetEntry = findPresetEntry(presetVal, catalog);

    syncDepthWidget(node, modelRow);

    if (findWidget(node, "sampler_mode")?.value === "custom") return;

    const defaults = modelRow?.sampler_defaults || {};
    const params = presetEntry?.params || {};
    const merged = { ...defaults, ...params };

    withSuppressedAutofill(node, () => {
        for (const key of ["temperature", "max_tokens"]) {
            if (merged[key] === undefined || merged[key] === null) continue;
            const w = findWidget(node, key);
            if (w) w.value = merged[key];
        }
        if (initialRefresh) return;
        const effortW = findWidget(node, "reasoning_effort");
        if (effortW) {
            effortW.value = typeof params.reasoning_effort === "string" ? params.reasoning_effort : "";
        }
        const thinkW = findWidget(node, "thinking");
        if (thinkW) {
            if (typeof params.enable_thinking === "boolean") {
                thinkW.value = params.enable_thinking ? "on" : "off";
            } else if (resetPresetDefaults) {
                thinkW.value = "model default";
            }
        }
    });
    node.setDirtyCanvas(true, true);
}

async function refreshCatalog(node) {
    if (node._h3AutoEditBusy || node.__h3Removed) return;
    node._h3AutoEditBusy = true;
    if (node.__h3FetchAbort) {
        node.__h3FetchAbort.abort();
    }
    const controller = new AbortController();
    node.__h3FetchAbort = controller;
    try {
        const baseWidget = findWidget(node, "base_url");
        const baseUrl = typeof baseWidget?.value === "string" ? baseWidget.value.trim() : "";
        const qs = baseUrl ? `?base_url=${encodeURIComponent(baseUrl)}` : "";
        const resp = await api.fetchApi(`${ROUTE}${qs}`, { signal: controller.signal });
        if (!resp.ok) return;
        const data = await resp.json();
        if (node.__h3Removed) return;
        node.__h3Catalog = data;
        updateConceptCombo(node, data?.concepts);
        const hl = data?.heylook;
        if (!hl || !hl.reachable) return;
        const modelIds = (hl.models || []).map((m) => m.id).filter(Boolean);
        const presetNames = (hl.presets || []).map((p) => p.name || p.id).filter(Boolean);
        upgradeToCombo(node, "model", modelIds, () =>
            applyModelAndPresetHints(node, node.__h3Catalog, { resetPresetDefaults: false }),
        );
        upgradeToCombo(node, "preset", presetNames, (val) => {
            if (!(val || "").trim()) {
                const smW = findWidget(node, "sampler_mode");
                if (smW && smW.value !== "heylook / preset default") {
                    withSuppressedAutofill(node, () => {
                        smW.value = "heylook / preset default";
                    });
                    node.setDirtyCanvas(true, true);
                }
            }
            applyModelAndPresetHints(node, node.__h3Catalog, { resetPresetDefaults: true });
        });
        applyModelAndPresetHints(node, data, { initialRefresh: true });
    } catch (_err) {
        // Keep blank defaults intact if heylook is offline; never inject host IPs into base_url.
    } finally {
        node._h3AutoEditBusy = false;
    }
}

app.registerExtension({
    name: "h3_explorations.auto_edit_heylook",
    nodeCreated(node) {
        if (!NODE_IDS.has(node.comfyClass)) return;

        let timer = null;
        const baseWidget = findWidget(node, "base_url");
        if (baseWidget && !baseWidget._h3AutoEditHooked) {
            baseWidget._h3AutoEditHooked = true;
            const origCb = baseWidget.callback;
            baseWidget.callback = function (...args) {
                const res = origCb ? origCb.apply(this, args) : undefined;
                if (timer) clearTimeout(timer);
                timer = setTimeout(() => {
                    refreshCatalog(node);
                }, 450);
                return res;
            };
        }

        for (const key of ["temperature", "max_tokens"]) {
            const w = findWidget(node, key);
            if (!w || w._h3AutoEditSamplerHooked) continue;
            w._h3AutoEditSamplerHooked = true;
            const orig = w.callback;
            w.callback = function (...args) {
                const res = orig ? orig.apply(this, args) : undefined;
                if (!node.__h3SuppressAutofill) {
                    const smW = findWidget(node, "sampler_mode");
                    if (smW && smW.value !== "custom") {
                        withSuppressedAutofill(node, () => {
                            smW.value = "custom";
                        });
                        node.setDirtyCanvas(true, true);
                    }
                }
                return res;
            };
        }

        if (!findWidget(node, "↻ Refresh heylook models & presets")) {
            const btn = node.addWidget("button", "↻ Refresh heylook models & presets", null, () => {
                refreshCatalog(node);
            });
            btn.serialize = false;
        }

        const clearSyncTimer = attachSyncPresetsButton(node, {
            api,
            app,
            onSynced: () => refreshCatalog(node),
        });

        const origOnRemoved = node.onRemoved;
        node.onRemoved = function () {
            node.__h3Removed = true;
            clearTimeout(timer);
            clearSyncTimer();
            if (node.__h3FetchAbort) node.__h3FetchAbort.abort();
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };

        refreshCatalog(node);
    },
});
