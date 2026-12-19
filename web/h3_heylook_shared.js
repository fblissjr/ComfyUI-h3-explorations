// Shared catalog & widget autofill helpers for H3 Heylook ComfyUI nodes.

export function findWidget(node, name) {
    return (node.widgets || []).find((w) => w.name === name);
}

export function withSuppressedAutofill(node, fn) {
    const prev = Boolean(node.__h3SuppressAutofill);
    node.__h3SuppressAutofill = true;
    try {
        return fn();
    } finally {
        node.__h3SuppressAutofill = prev;
    }
}

export function isExtendOverlayPrompt(text) {
    return /^\s*(?:@extend:(?:prepend|append)(?:\s|$)|<!--\s*H3_EXTEND:(?:prepend|append)\s*-->)/i.test(
        text || "",
    );
}

export function isExtendOverlayPreset(entry) {
    if (!entry || typeof entry !== "object") return false;
    const kind = String(entry.kind || "").trim().toLowerCase();
    if (kind === "addon") return true;
    if (kind === "media" || kind === "sampler") return false;
    const pm = String(entry.prompt_mode || "").trim().toLowerCase();
    if (pm === "prepend" || pm === "append") return true;
    return isExtendOverlayPrompt(entry.system_prompt);
}

export function notifyToast(app, severity, summary, detail) {
    app?.extensionManager?.toast?.add?.({
        severity,
        summary,
        detail,
        life: severity === "warn" || severity === "error" ? 6000 : 4000,
    });
}

function replaceWidget(node, widgetName, widgetType, initialValue, callback, options) {
    const existing = findWidget(node, widgetName);
    if (!existing) return null;
    const idx = node.widgets.indexOf(existing);
    if (idx < 0) return existing;
    const label = existing.label || widgetName;
    const tooltip = existing.tooltip;
    const origInp = node.inputs?.find(
        (i) => i && (i._widget === existing || i.widget?.name === widgetName || i.name === widgetName),
    );
    const savedWidgetMeta = origInp?.widget ? { ...origInp.widget } : { name: widgetName };

    if (typeof node.removeWidget === "function") {
        // Delete the old Vue/LiteGraph widget state before addWidget so ensureUniqueWidgetNames does not append '#1'.
        node.removeWidget(existing);
    } else {
        existing.name = `__h3_replacing_${widgetName}`;
        node.widgets.splice(idx, 1);
    }

    const nextW = options
        ? node.addWidget(widgetType, widgetName, initialValue, callback, options)
        : node.addWidget(widgetType, widgetName, initialValue, callback);
    if (!nextW) return null;
    nextW.name = widgetName;
    nextW.label = label;
    if (tooltip !== undefined) nextW.tooltip = tooltip;

    const addedIdx = node.widgets.indexOf(nextW);
    if (addedIdx >= 0 && addedIdx !== idx) {
        node.widgets.splice(addedIdx, 1);
        node.widgets.splice(idx, 0, nextW);
    }
    if (origInp && !origInp.widget) {
        origInp.widget = savedWidgetMeta;
    }
    node.setDirtyCanvas(true, true);
    return nextW;
}

export function upgradeToCombo(node, widgetName, rawValues, onUserChange) {
    const existing = findWidget(node, widgetName);
    if (!existing) return null;
    const current = existing.value ?? "";
    const unique = [];
    const seen = new Set([""]);
    if (current && !seen.has(current)) {
        unique.push(current);
        seen.add(current);
    }
    for (const v of rawValues || []) {
        const s = typeof v === "string" ? v : String(v ?? "");
        if (s && !seen.has(s)) {
            unique.push(s);
            seen.add(s);
        }
    }
    const values = ["", ...unique];

    if (existing.type === "combo") {
        existing.options = { ...(existing.options || {}), values };
        if (!values.includes(existing.value)) {
            withSuppressedAutofill(node, () => {
                existing.value = "";
            });
        }
        node.setDirtyCanvas(true, true);
        return existing;
    }

    return replaceWidget(
        node,
        widgetName,
        "combo",
        values.includes(current) ? current : "",
        function (val) {
            node.setDirtyCanvas(true, true);
            if (!node.__h3SuppressAutofill && onUserChange) {
                return onUserChange(val);
            }
        },
        { values },
    );
}

export function downgradeToText(node, widgetName, initialValue = "", onUserChange = null) {
    const existing = findWidget(node, widgetName);
    if (!existing) return null;
    if (existing.type !== "combo") return existing;
    return replaceWidget(
        node,
        widgetName,
        "text",
        initialValue,
        function (val) {
            node.setDirtyCanvas(true, true);
            if (!node.__h3SuppressAutofill && onUserChange) {
                return onUserChange(val);
            }
        },
    );
}

export function isAcceptedReasoningEffort(rawEffort, modelRow, effortW) {
    const effort = typeof rawEffort === "string" ? rawEffort.trim() : "";
    if (!effort) return false;
    const depth = modelRow?.thinking_depth;
    if (!depth || typeof depth !== "object") return false;
    const unknownMode = String(depth.unknown || "").toLowerCase();
    if (unknownMode === "verbatim") return true;
    const values = Array.isArray(depth.values)
        ? depth.values
        : Array.isArray(modelRow?.depth_values)
          ? modelRow.depth_values
          : [];
    const offSet = new Set((depth.off || []).map((v) => String(v).toLowerCase()));
    const filtered = values.filter((v) => !offSet.has(String(v).toLowerCase()));
    const aliases = depth.aliases && typeof depth.aliases === "object" ? depth.aliases : {};
    if (filtered.includes(effort) || Object.prototype.hasOwnProperty.call(aliases, effort)) {
        return true;
    }
    return Boolean(
        effortW &&
            effortW.type === "combo" &&
            Array.isArray(effortW.options?.values) &&
            effortW.options.values.includes(effort),
    );
}

export function updateConceptCombo(node, concepts) {
    const widget = findWidget(node, "concept");
    if (!widget || !Array.isArray(concepts) || concepts.length === 0) return;
    const values = [...concepts];
    const cur = typeof widget.value === "string" ? widget.value : "";
    if (cur && !values.includes(cur)) {
        values.push(cur);
    }
    widget.options = { ...(widget.options || {}), values };
    node.setDirtyCanvas(true, true);
}

export function resolveActiveModelRow(node, catalog, hasVisionInput = false) {
    const models = catalog?.heylook?.models || [];
    if (!models.length) return null;
    const wanted = (findWidget(node, "model")?.value || "").trim();
    if (wanted) {
        return models.find((m) => m.id === wanted) || null;
    }
    const fit = hasVisionInput
        ? models.filter((m) => Array.isArray(m.capabilities) && m.capabilities.includes("vision"))
        : models;
    const pool = fit.length ? fit : models;
    const resident = new Set(catalog?.heylook?.resident_models || []);
    return pool.find((m) => resident.has(m.id)) || pool[0] || null;
}

export function findPresetEntry(presetValue, catalog) {
    const presets = catalog?.heylook?.presets || [];
    const wanted = (presetValue || "").trim();
    if (!wanted) return null;
    const lower = wanted.toLowerCase();
    return (
        presets.find((p) => p.id === wanted || p.external_key === wanted || p.name === wanted) ||
        presets.find((p) => (p.name || "").toLowerCase() === lower) ||
        null
    );
}

export function isKnownCatalogPrompt(text, catalog) {
    const trimmed = (text || "").trim();
    if (!trimmed || !catalog) return false;
    const locals = catalog.local_prompts || {};
    for (const v of Object.values(locals)) {
        if ((v || "").trim() === trimmed) return true;
    }
    const footers = catalog.aspect_ratio_footers || {};
    const footerList = [footers.t2i, footers.edit].filter((f) => typeof f === "string" && f.trim());
    const presets = catalog.heylook?.presets || [];
    for (const p of presets) {
        const pTrim = (p?.system_prompt || "").trim();
        if (!pTrim) continue;
        if (pTrim === trimmed) return true;
        for (const f of footerList) {
            if (`${pTrim}\n\n${f.trim()}` === trimmed) return true;
        }
    }
    const canon = catalog.canonical_presets || {};
    for (const entry of Object.values(canon)) {
        const cTrim = (typeof entry === "object" ? entry?.system_prompt : "")?.trim() || "";
        if (cTrim && cTrim === trimmed) return true;
    }
    return false;
}

export function resolveCanonicalPrompt(mode, catalog) {
    if (!catalog) return "";
    const canon = catalog.canonical_presets?.[mode];
    if (canon && typeof canon === "object") {
        const live = canon.id || canon.name ? findPresetEntry(canon.id || canon.name, catalog) : null;
        const effEntry = live || canon;
        const sys = ((live?.system_prompt ?? canon.system_prompt) || "").trim();
        if (sys && !isExtendOverlayPreset(effEntry)) {
            return sys;
        }
    } else if (typeof canon === "string" && canon.trim()) {
        const entry = findPresetEntry(canon, catalog);
        const sys = (entry?.system_prompt || "").trim();
        if (sys && !isExtendOverlayPreset(entry)) {
            return sys;
        }
    }
    return catalog.local_prompts?.[mode] || "";
}

export function syncDepthWidget(node, modelRow, onUserChange) {
    const effortW = findWidget(node, "reasoning_effort");
    if (!effortW) return;
    if (node.__h3EffortBaseTooltip === undefined) {
        node.__h3EffortBaseTooltip = effortW.tooltip || "";
    }
    const depth = modelRow?.thinking_depth || {};
    const values = Array.isArray(depth.values)
        ? depth.values
        : Array.isArray(modelRow?.depth_values)
          ? modelRow.depth_values
          : [];
    const offSet = new Set((depth.off || []).map((v) => String(v).toLowerCase()));
    const filtered = values.filter((v) => !offSet.has(String(v).toLowerCase()));
    const aliases = depth.aliases && typeof depth.aliases === "object" ? depth.aliases : {};
    const unknownMode = String(depth.unknown || "").toLowerCase();

    if (unknownMode === "verbatim") {
        const wasCombo = effortW.type === "combo";
        const prevVal = String(effortW.value || "");
        const nextVal =
            wasCombo &&
            prevVal &&
            !filtered.includes(prevVal) &&
            !Object.prototype.hasOwnProperty.call(aliases, prevVal)
                ? ""
                : prevVal;
        const textW = downgradeToText(node, "reasoning_effort", nextVal, onUserChange);
        if (textW) {
            if (textW.value !== nextVal) {
                withSuppressedAutofill(node, () => {
                    textW.value = nextVal;
                });
            }
            const suffix = filtered.length
                ? ` (verbatim; suggested: ${filtered.join(", ")})`
                : " (verbatim)";
            textW.tooltip = `${node.__h3EffortBaseTooltip}${suffix}`;
        }
        node.setDirtyCanvas(true, true);
    } else if (filtered.length > 0) {
        const cur = typeof effortW.value === "string" ? effortW.value.trim() : "";
        if (cur && !filtered.includes(cur) && !Object.prototype.hasOwnProperty.call(aliases, cur)) {
            withSuppressedAutofill(node, () => {
                effortW.value = "";
            });
        }
        const combo = upgradeToCombo(node, "reasoning_effort", filtered, onUserChange);
        if (combo) {
            const cleanValues = ["", ...filtered];
            combo.options = { ...(combo.options || {}), values: cleanValues };
            if (!cleanValues.includes(combo.value) && !Object.prototype.hasOwnProperty.call(aliases, combo.value)) {
                withSuppressedAutofill(node, () => {
                    combo.value = "";
                });
            }
            combo.tooltip = node.__h3EffortBaseTooltip;
            node.setDirtyCanvas(true, true);
        }
    } else {
        if (effortW.type === "combo") {
            effortW.options = { ...(effortW.options || {}), values: [""] };
        }
        if (effortW.value !== "") {
            withSuppressedAutofill(node, () => {
                effortW.value = "";
            });
        }
        effortW.tooltip = node.__h3EffortBaseTooltip;
        node.setDirtyCanvas(true, true);
    }
}

export function attachSyncPresetsButton(node, { api, app, onSynced } = {}) {
    if (!node) return () => {};
    let syncResetTimer = null;
    const existing = findWidget(node, "sync_heylook_presets");
    if (existing) {
        return () => clearTimeout(syncResetTimer);
    }

    const syncBtn = node.addWidget(
        "button",
        "sync_heylook_presets",
        "Sync presets with heylook",
        async () => {
            if (node.__h3Syncing || node.__h3Removed) return;
            node.__h3Syncing = true;
            clearTimeout(syncResetTimer);
            syncBtn.label = "Syncing presets...";
            node.setDirtyCanvas(true, true);
            try {
                const baseUrl = (findWidget(node, "base_url")?.value || "").trim();
                const resp = await api.fetchApi("/h3_heylook/presets/sync", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ base_url: baseUrl }),
                });
                let data = null;
                try {
                    data = await resp.json();
                } catch (_) {
                    data = null;
                }
                if (node.__h3Removed) return;
                if (!resp.ok || !data?.reachable) {
                    const errMsg = data?.error || `HTTP ${resp.status}`;
                    syncBtn.label = "Sync failed (offline)";
                    notifyToast(app, "warn", "Heylook preset sync failed", errMsg);
                    return;
                }
                const counts = data.counts || {};
                const parts = Object.entries(counts)
                    .filter(([, count]) => Number(count) > 0)
                    .map(([outcome, count]) => `${count} ${outcome}`);
                const summary = parts.length ? parts.join(", ") : "0 presets processed";
                const hasWarnings = Boolean(
                    counts.conflict ||
                    counts.conflict_409 ||
                    counts.keep_remote ||
                    (Array.isArray(data.presets) && data.presets.some((row) => row?.warning)),
                );
                if (onSynced) {
                    await onSynced(data);
                }
                if (node.__h3Removed) return;
                syncBtn.label = hasWarnings ? `Synced (${summary})` : "Presets synced";
                notifyToast(app, hasWarnings ? "warn" : "info", "Heylook presets synced", summary);
            } catch (err) {
                if (!node.__h3Removed) {
                    const errMsg = err?.message || String(err);
                    syncBtn.label = "Sync failed (offline)";
                    notifyToast(app, "warn", "Heylook preset sync failed", errMsg);
                }
            } finally {
                node.__h3Syncing = false;
                if (!node.__h3Removed) {
                    node.setDirtyCanvas(true, true);
                    syncResetTimer = setTimeout(() => {
                        if (node.__h3Removed) return;
                        syncBtn.label = "Sync presets with heylook";
                        node.setDirtyCanvas(true, true);
                    }, 4000);
                }
            }
        },
    );
    syncBtn.serialize = false;
    return () => {
        clearTimeout(syncResetTimer);
    };
}
