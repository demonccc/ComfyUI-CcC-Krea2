import { app } from "../../scripts/app.js";

// Consolidated from the existing compactLoader frontend behavior.
// LoRA stacks use ComfyUI's native BOOLEAN, COMBO, FLOAT and STRING widgets.
// Keep widget types, callbacks and workflow serialization untouched.
const NATIVE_LORA_NODES = new Set([
    "CcCKrea2LoRALoader",
    "CcCKrea2LoRAStack",
    "CcCKrea2LoRAStackWithPrompt",
]);

const T2I_LEGACY_ASPECT_RATIOS = new Set([
    "1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "custom",
]);

// Shared aspect/MP canvas preset for Latent and T2I.
const LATENT_ASPECT_RATIOS = {
    "1:1": [1, 1], "4:3": [4, 3], "3:4": [3, 4],
    "3:2": [3, 2], "2:3": [2, 3], "16:9": [16, 9], "9:16": [9, 16],
};
const LATENT_MP_UNIT = 1024 * 1024;
function latentPresetBounds(ratio) {
    const [a, b] = LATENT_ASPECT_RATIOS[ratio] ?? LATENT_ASPECT_RATIOS["1:1"];
    const spread = Math.max(a / b, b / a);
    return [spread, 4 / spread];
}
function latentPresetDimensions(ratio, mp) {
    const [a, b] = LATENT_ASPECT_RATIOS[ratio] ?? LATENT_ASPECT_RATIOS["1:1"];
    const [lower, upper] = latentPresetBounds(ratio);
    const area = Math.max(lower, Math.min(upper, Number(mp) || lower)) * LATENT_MP_UNIT;
    const w = Math.max(1024, Math.min(2048, Math.round(Math.sqrt(area * a / b) / 16) * 16));
    const h = Math.max(1024, Math.min(2048, Math.round(Math.sqrt(area * b / a) / 16) * 16));
    return [w, h];
}
// Remove the obsolete geometry_policy combo from saved positional values.
function migrateRemovedGeometryPolicy(info) {
    const values = info?.widgets_values;
    if (!Array.isArray(values)) return;
    const index = values.findIndex(v =>
        v === "nearest_krea_aspect" || v === "preserve_aspect_krea_bounds");
    if (index >= 0) values.splice(index, 1);
}

function migrateLegacyLatentPreset(info, node) {
    const values = info?.widgets_values;
    if (!Array.isArray(values)) return;
    const index = node.widgets?.findIndex(w => w.name === "aspect_ratio") ?? -1;
    if (index < 0) return;
    const legacy = values[index];
    if (typeof legacy !== "string" || !/^\d+ x \d+/.test(legacy)) return;
    const dims = legacy.match(/^(\d+) x (\d+)/);
    const ratio = legacy.match(/\|\s*([0-9]+:[0-9]+)/)?.[1] ?? "1:1";
    const chosen = LATENT_ASPECT_RATIOS[ratio] ? ratio : "1:1";
    const width = Number(dims?.[1]) || 1024;
    const height = Number(dims?.[2]) || 1024;
    const [lower, upper] = latentPresetBounds(chosen);
    const mp = Math.max(lower, Math.min(upper, width * height / LATENT_MP_UNIT));
    // Old schema has one preset_size widget. New schema has aspect_ratio + megapixels.
    values.splice(index, 1, chosen, mp);
}

// The Python nodes expose only Visual and Semantic. Saved workflows can carry
// obsolete combo choices, so constrain both the values and the current selection.
function normalizeVisionMode(widget) {
    if (!widget) return;
    if (widget.options) widget.options.values = ["visual", "semantic"];
    if (widget.value === "reference") widget.value = "visual";
    else if (!["visual", "semantic"].includes(widget.value)) widget.value = "visual";
}

function setWidgetDisabled(node, name, disabled) {
    const widget = node.widgets?.find((w) => w.name === name);
    if (!widget) return;
    const next = Boolean(disabled);
    widget.disabled = next;
    // DOM-backed STRING/textarea widgets are not canvas widgets. Keep their
    // actual input element in sync with LiteGraph/Nodes 2.0 disabled state.
    if (widget.element) {
        widget.element.disabled = next;
        widget.element.readOnly = next;
        widget.element.querySelectorAll?.("input, textarea, select, button")
            .forEach((element) => { element.disabled = next; });
    }
    widget.triggerDraw?.();
}

// A fixed 20ms timer is not a reliable widget-initialization barrier, especially
// when a saved workflow creates nodes before their widgets or DOM controls exist.
// Refresh immediately, on the next frames, and after ComfyUI restores node values.
function scheduleWidgetRefresh(node, refresh) {
    refresh();
    requestAnimationFrame(() => {
        refresh();
        requestAnimationFrame(refresh);
    });
    // ComfyUI may attach restored widgets after nodeCreated. Refresh after
    // graph insertion too; avoid relying solely on transient timers.
    const originalAdded = node.onAdded;
    node.onAdded = function (...args) {
        const result = originalAdded?.apply(this, args);
        refresh();
        requestAnimationFrame(refresh);
        return result;
    };
}

function normalizeT2ICurrentWidgets(node) {
    const find = name => node.widgets?.find(w => w.name === name);
    const mode = find("dimensions"), aspect = find("aspect_ratio"), mp = find("megapixels");
    const batch = find("batch_size");
    if (mode && !["preset", "fixed"].includes(mode.value)) mode.value = "preset";
    if (aspect && !LATENT_ASPECT_RATIOS[aspect.value]) aspect.value = "1:1";
    if (mp && !Number.isFinite(Number(mp.value))) mp.value = 1;
    if (batch && (!Number.isFinite(Number(batch.value)) || Number(batch.value) < 1 || Number(batch.value) > 64))
        batch.value = 1;
}
function legacyT2IRatio(values) {
    const aspect = String(values?.[1] ?? "");
    if (!T2I_LEGACY_ASPECT_RATIOS.has(aspect)) return null;
    if (aspect !== "custom") {
        const [a, b] = aspect.split(":").map(Number);
        return a > 0 && b > 0 ? a / b : null;
    }
    const index = values.length >= 11 ? 8 : 4;
    const w = Number(values[index]), h = Number(values[index + 1]);
    return w > 0 && h > 0 ? w / h : 1;
}
function migrateLegacyT2IWidgets(node, values) {
    if (!Array.isArray(values) || !T2I_LEGACY_ASPECT_RATIOS.has(String(values[1] ?? ""))) return false;
    const ratio = legacyT2IRatio(values) ?? 1;
    const aspect = Object.keys(LATENT_ASPECT_RATIOS).reduce((best, candidate) => {
        const [w, h] = LATENT_ASPECT_RATIOS[candidate];
        const [bw, bh] = LATENT_ASPECT_RATIOS[best];
        return Math.abs(Math.log((w / h) / ratio)) < Math.abs(Math.log((bw / bh) / ratio)) ? candidate : best;
    }, "1:1");
    const [lo, hi] = latentPresetBounds(aspect);
    const mp = Math.max(lo, Math.min(hi, (Number(values[2]) || 1) * (1000000 / LATENT_MP_UNIT)));
    const assign = (name, value) => {
        const widget = node.widgets?.find(w => w.name === name);
        if (widget) widget.value = value;
    };
    assign("dimensions", "preset");
    assign("aspect_ratio", aspect);
    assign("megapixels", mp);
    assign("batch_size", Math.max(1, Math.min(64, Number(values[3]) || 1)));
    const negativeIndex = values.length >= 11 ? 10 : 6;
    assign("negative_prompt", String(values[negativeIndex] ?? ""));
    node.setDirtyCanvas?.(true, true);
    return true;
}
function migrateT2IPresetLabel(info, node) {
    if (!Array.isArray(info?.widgets_values)) return;
    const index = node.widgets?.findIndex(w => w.name === "aspect_ratio") ?? -1;
    if (index < 0) return;
    const old = info.widgets_values[index];
    const dims = String(old ?? "").match(/^(\d+) x (\d+)/);
    if (!dims) return;
    const aspect = String(old).match(/\|\s*([0-9]+:[0-9]+)/)?.[1] ?? "1:1";
    const chosen = LATENT_ASPECT_RATIOS[aspect] ? aspect : "1:1";
    const [lo, hi] = latentPresetBounds(chosen);
    const mp = Math.max(lo, Math.min(hi, Number(dims[1]) * Number(dims[2]) / LATENT_MP_UNIT));
    info.widgets_values.splice(index, 1, chosen, mp);
}

function setupLoraDisabledState(node, attempts = 0) {
    if (node.__cccLoraDisabledInstalled) return;
    const count = 5;
    const find = (name) => node.widgets?.find((widget) => widget.name === name);

    if (!find("lora_1_enabled")) {
        if (attempts < 20) requestAnimationFrame(() => setupLoraDisabledState(node, attempts + 1));
        return;
    }

    node.__cccLoraDisabledInstalled = true;
    const refresh = () => {
        for (let i = 1; i <= count; i++) {
            const enabled = find(`lora_${i}_enabled`)?.value === true;
            for (const suffix of ["name", "strength", "prompt_position", "prompt"]) {
                const widget = find(`lora_${i}_${suffix}`);
                if (widget) setWidgetDisabled(node, widget.name, !enabled);
            }
        }
        node.setDirtyCanvas?.(true, true);
    };

    for (let i = 1; i <= count; i++) {
        const toggle = find(`lora_${i}_enabled`);
        if (!toggle) continue;
        const originalCallback = toggle.callback;
        toggle.callback = function (...args) {
            const result = originalCallback?.apply(this, args);
            refresh();
            return result;
        };
    }

    const originalConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = originalConfigure?.apply(this, args);
        refresh();
        return result;
    };
    refresh();
}

app.registerExtension({
    name: "CcC.Krea2",
    async nodeCreated(node) {
        if (!node || !node.comfyClass) return;
        if (NATIVE_LORA_NODES.has(node.comfyClass)) setupLoraDisabledState(node);

        if (node.comfyClass === "CcCKrea2LayoutCell") {
            const find = (name) => node.widgets?.find(w => w.name === name);
            const refresh = () => {
                const placement = find("placement")?.value ?? "cell";
                const fit = find("fit")?.value ?? "contain";
                setWidgetDisabled(node, "row", placement === "full_column");
                setWidgetDisabled(node, "column", placement === "full_row");
                const hasPosition = fit === "crop" || fit === "fit";
                setWidgetDisabled(node, "resize_percent", fit !== "crop");
                for (const name of ["horizontal_position", "vertical_position", "offset_x", "offset_y"]) {
                    setWidgetDisabled(node, name, !hasPosition);
                }
                node.setDirtyCanvas?.(true, true);
            };
            for (const name of ["placement", "fit"]) {
                const widget = find(name);
                if (!widget) continue;
                const old = widget.callback;
                widget.callback = function (...args) {
                    const result = old?.apply(this, args);
                    refresh();
                    return result;
                };
            }
            const oldConfigure = node.onConfigure;
            node.onConfigure = function (...args) {
                const result = oldConfigure?.apply(this, args);
                refresh();
                return result;
            };
            scheduleWidgetRefresh(node, refresh);
        }

        if (node.comfyClass === "CcCKrea2Mask") {
            const find = (name) => node.widgets?.find((w) => w.name === name);
            const refresh = () => {
                const usingMask = find("source")?.value === "mask";
                setWidgetDisabled(node, "prompt", usingMask);
                setWidgetDisabled(node, "confidence", usingMask);
                setWidgetDisabled(node, "unload_sam_model", usingMask);
                node.setDirtyCanvas?.(true, true);
            };
            const source = find("source");
            if (source) {
                const original = source.callback;
                source.callback = function (...args) {
                    const result = original?.apply(this, args);
                    refresh();
                    return result;
                };
            }
            const originalConfigure = node.onConfigure;
            node.onConfigure = function (info, ...rest) {
                const result = originalConfigure?.call(this, info, ...rest);
                const saved = info?.widgets_values;
                if (Array.isArray(saved) && typeof saved[4] === "boolean" &&
                    typeof saved[5] === "string") {
                    // Previous order: unload, composite_color, [invert].
                    // Current order: composite_color, invert, unload (last).
                    const color = find("composite_color");
                    const invert = find("invert");
                    const unload = find("unload_sam_model");
                    if (color) color.value = saved[5];
                    if (invert) invert.value = typeof saved[6] === "boolean" ? saved[6] : false;
                    if (unload) unload.value = saved[4];
                }
                refresh();
                return result;
            };
            scheduleWidgetRefresh(node, refresh);
        }

        if (node.comfyClass === "CcCKrea2Reference") {
            const find = (name) => node.widgets?.find((w) => w.name === name);
            const refresh = () => {
                normalizeVisionMode(find("vision_mode"));
                const visual = find("vae_rope_enable")?.value === true;
                const vision = find("vision_enable")?.value === true;
                for (const widget of node.widgets ?? []) {
                    if (widget.name.startsWith("vae_rope_") && widget.name !== "vae_rope_enable") {
                        setWidgetDisabled(node, widget.name, !visual);
                    } else if (widget.name.startsWith("vision_") && widget.name !== "vision_enable") {
                        setWidgetDisabled(node, widget.name, !vision);
                    }
                }
                const fit = find("vae_rope_reference_fit")?.value ?? "native";
                setWidgetDisabled(node, "vae_rope_placement_grid", !visual || fit === "crop");
                setWidgetDisabled(node, "vae_rope_rope_geometry", !visual || fit === "native");
                setWidgetDisabled(node, "vision_max_edge", !vision || find("vision_resize")?.value !== true);
                setWidgetDisabled(node, "vision_instruction", !vision);
                setWidgetDisabled(node, "vae_rope_prompt_annotation", !visual);
                node.setDirtyCanvas?.(true, true);
            };
            for (const name of ["vae_rope_enable", "vae_rope_reference_fit",
                                "vision_enable", "vision_resize", "vision_mode", "vision_guidance_seed_mode"]) {
                const widget = find(name);
                if (!widget) continue;
                const original = widget.callback;
                widget.callback = function (...args) {
                    const result = original?.apply(this, args);
                    refresh();
                    return result;
                };
            }
            const configure = node.onConfigure;
            node.onConfigure = function (...args) {
                const result = configure?.apply(this, args);
                refresh();
                return result;
            };
            scheduleWidgetRefresh(node, refresh);
        }

        if (node.comfyClass === "CcCKrea2VisualReference") {
            const semanticWidget = node.widgets?.find((w) => w.name === "semantic");
            const semanticResizeWidget = node.widgets?.find((w) => w.name === "semantic_resize");
            const fitWidget = node.widgets?.find((w) => w.name === "reference_fit");

            const setDisabled = (name, disabled) => setWidgetDisabled(node, name, disabled);

            const updateSemanticState = () => {
                const enabled = semanticWidget?.value === true;
                const resizeEnabled = enabled && semanticResizeWidget?.value === true;
                setDisabled("semantic_resize", !enabled);
                setDisabled("semantic_grounding_px", !resizeEnabled);
                setDisabled("prompt_annotation", !enabled);
            };

            const updateFitState = () => {
                const mode = fitWidget?.value ?? "native";
                const crop = mode === "crop";
                setDisabled("placement_grid", crop);
                setDisabled("rope_geometry", mode === "native");
                if (mode === "native") {
                    const geometry = node.widgets?.find((w) => w.name === "rope_geometry");
                    if (geometry) geometry.value = "source";
                }
                if (crop) {
                    const placement = node.widgets?.find((w) => w.name === "placement_grid");
                    if (placement) placement.value = "inside";
                }
            };

            for (const [widget, callback] of [
                [semanticWidget, updateSemanticState],
                ...["latent_vision_resize", "latent_vision_mode", "latent_vision_guidance_seed_mode"]
                    .map(name => [node.widgets?.find(w => w.name === name), updateSemanticState]),
                [semanticResizeWidget, updateSemanticState],
                [fitWidget, updateFitState],
            ]) {
                if (!widget) continue;
                const originalCallback = widget.callback;
                widget.callback = function () {
                    if (originalCallback) originalCallback.apply(this, arguments);
                    callback();
                };
            }

            scheduleWidgetRefresh(node, () => {
                updateSemanticState();
                updateFitState();
                node.setDirtyCanvas?.(true, true);
            });
        }

        if (node.comfyClass === "CcCKrea2VisionReference") {
            const refresh = () => {
                normalizeVisionMode(node.widgets?.find(w => w.name === "mode"));
                node.setDirtyCanvas?.(true, true);
            };
            const originalConfigure = node.onConfigure;
            node.onConfigure = function (...args) {
                const result = originalConfigure?.apply(this, args);
                refresh();
                return result;
            };
            scheduleWidgetRefresh(node, refresh);
        }

        if (node.comfyClass === "CcCKrea2TextToImage") {
            const find = name => node.widgets?.find(w => w.name === name);
            const dimensionsWidget = find("dimensions");
            const aspectWidget = find("aspect_ratio");
            const mpWidget = find("megapixels");
            const resolutionWidget = node.addWidget?.(
                "text", "Preset resolution", "1024 x 1024", () => {}, { serialize: false }
            );
            if (resolutionWidget) resolutionWidget.disabled = true;

            const updateDimensionsState = () => {
                normalizeT2ICurrentWidgets(node);
                const mode = dimensionsWidget?.value ?? "preset";
                setWidgetDisabled(node, "aspect_ratio", mode !== "preset");
                setWidgetDisabled(node, "megapixels", mode !== "preset");
                setWidgetDisabled(node, "width", mode !== "fixed");
                setWidgetDisabled(node, "height", mode !== "fixed");
                if (aspectWidget && mpWidget) {
                    const [low, high] = latentPresetBounds(aspectWidget.value);
                    const min = Math.ceil((low - 1e-9) * 100) / 100;
                    const max = Math.floor((high + 1e-9) * 100) / 100;
                    mpWidget.options ??= {};
                    mpWidget.options.min = min;
                    mpWidget.options.max = max;
                    mpWidget.value = Math.max(min, Math.min(max, Number(mpWidget.value) || min));
                    const [w, h] = latentPresetDimensions(aspectWidget.value, mpWidget.value);
                    if (resolutionWidget) resolutionWidget.value = `${w} x ${h} (${(w * h / LATENT_MP_UNIT).toFixed(2)} MP)`;
                }
                node.setDirtyCanvas?.(true, true);
            };

            for (const widget of [dimensionsWidget, aspectWidget, mpWidget]) {
                if (!widget) continue;
                const originalCallback = widget.callback;
                widget.callback = function (...args) {
                    const result = originalCallback?.apply(this, args);
                    updateDimensionsState();
                    return result;
                };
            }

            const originalConfigure = node.onConfigure;
            node.onConfigure = function (info, ...rest) {
                const legacyValues = Array.isArray(info?.widgets_values)
                    ? [...info.widgets_values] : null;
                migrateT2IPresetLabel(info, node);
                migrateRemovedGeometryPolicy(info);
                const result = originalConfigure?.call(this, info, ...rest);
                if (legacyValues) migrateLegacyT2IWidgets(node, legacyValues);
                updateDimensionsState();
                return result;
            };
            scheduleWidgetRefresh(node, updateDimensionsState);
        }

        if (node.comfyClass === "CcCKrea2Latent") {
            const dimensionsWidget = node.widgets?.find((w) => w.name === "dimensions");
            const contentWidget = node.widgets?.find((w) => w.name === "content");
            const aspectWidget = node.widgets?.find((w) => w.name === "aspect_ratio");
            const mpWidget = node.widgets?.find((w) => w.name === "megapixels");
            const contentFitWidget = node.widgets?.find((w) => w.name === "content_fit");
            const visionEnableWidget = node.widgets?.find((w) => w.name === "latent_vision_enable");

            const setDisabled = (name, disabled) => setWidgetDisabled(node, name, disabled);

            // Display the actual aligned resolution without adding a Python input.
            const resolutionWidget = node.addWidget?.(
                "text", "Preset resolution", "1024 x 1024", () => {}, { serialize: false }
            );
            if (resolutionWidget) resolutionWidget.disabled = true;

            const updateDimensionsState = () => {
                const mode = dimensionsWidget?.value ?? "preset";
                setDisabled("width", mode !== "fixed");
                setDisabled("height", mode !== "fixed");
                setDisabled("aspect_ratio", mode !== "preset");
                setDisabled("megapixels", mode !== "preset");
                if (aspectWidget && mpWidget) {
                    if (!LATENT_ASPECT_RATIOS[aspectWidget.value]) aspectWidget.value = "1:1";
                    const [low, high] = latentPresetBounds(aspectWidget.value);
                    // Round the UI endpoints inward; Python always enforces exact bounds.
                    const min = Math.ceil((low - 1e-9) * 100) / 100;
                    const max = Math.floor((high + 1e-9) * 100) / 100;
                    mpWidget.options ??= {};
                    mpWidget.options.min = min;
                    mpWidget.options.max = max;
                    mpWidget.value = Math.max(min, Math.min(max, Number(mpWidget.value) || min));
                    const [w, h] = latentPresetDimensions(aspectWidget.value, mpWidget.value);
                    if (resolutionWidget) resolutionWidget.value = `${w} x ${h} (${(w * h / LATENT_MP_UNIT).toFixed(2)} MP)`;
                }
                if (resolutionWidget) resolutionWidget.disabled = true;
                node.setDirtyCanvas?.(true, true);
            };

            const updateContentState = () => {
                const fromImage = contentWidget?.value === "from_image";
                setDisabled("content_fit", !fromImage);
            };

            const updateVisionState = () => {
                // Empty target latents have no source image for Vision analysis.
                // Clear the switch, rather than just greying it out while true.
                if (contentWidget?.value !== "from_image" && visionEnableWidget) {
                    visionEnableWidget.value = false;
                }
                normalizeVisionMode(node.widgets?.find(w => w.name === "latent_vision_mode"));
                const enabled = visionEnableWidget?.value === true && contentWidget?.value === "from_image";
                // The enable switch must remain interactive when content comes
                // from an image. Do not disable it with the dependent controls.
                for (const widget of node.widgets ?? []) {
                    if (widget.name.startsWith("latent_vision_") &&
                        widget.name !== "latent_vision_enable") {
                        setWidgetDisabled(node, widget.name, !enabled);
                    }
                }
                setWidgetDisabled(node, "latent_vision_enable",
                    contentWidget?.value !== "from_image");
                setWidgetDisabled(node, "latent_vision_max_edge", !enabled ||
                    node.widgets?.find(w => w.name === "latent_vision_resize")?.value !== true);

                node.setDirtyCanvas?.(true, true);
            };

            for (const [widget, callback] of [
                [dimensionsWidget, updateDimensionsState],
                [aspectWidget, updateDimensionsState],
                [mpWidget, updateDimensionsState],
                [contentWidget, () => { updateContentState(); updateVisionState(); }],
                [contentFitWidget, updateContentState],
                [visionEnableWidget, updateVisionState],
                ...["latent_vision_resize", "latent_vision_mode", "latent_vision_guidance_seed_mode"]
                    .map(name => [node.widgets?.find(w => w.name === name), updateVisionState]),
            ]) {
                if (!widget) continue;
                const originalCallback = widget.callback;
                widget.callback = function () {
                    if (originalCallback) originalCallback.apply(this, arguments);
                    callback();
                };
            }

            const originalConfigure = node.onConfigure;
            node.onConfigure = function (info, ...rest) {
                migrateLegacyLatentPreset(info, node);
                migrateRemovedGeometryPolicy(info);
                const result = originalConfigure?.call(this, info, ...rest);
                updateDimensionsState();
                updateContentState();
                updateVisionState();
                return result;
            };

            scheduleWidgetRefresh(node, () => {
                updateDimensionsState();
                updateContentState();
                updateVisionState();
                node.setDirtyCanvas?.(true, true);
            });
        }


        if (node.comfyClass === "CcCKrea2EditPromptCreator") {
            // Existing prompt-creator title behavior consolidated here.
            const modeWidget = node.widgets?.find((w) => w.name === "mode");
            if (modeWidget) {
                const updateTitle = () => {
                    const mode = modeWidget.value ?? "enhance";
                    const current = String(node.title ?? "");
                    if (!current || current === "Krea2 CcC Edit Prompt Creator" ||
                        current.startsWith("Prompt Creator - ")) {
                        node.title = `Prompt Creator - ${mode}`;
                    }
                    node.setDirtyCanvas?.(true, true);
                };
                const originalCallback = modeWidget.callback;
                modeWidget.callback = function (...args) {
                    const result = originalCallback?.apply(this, args);
                    updateTitle();
                    return result;
                };
                setTimeout(updateTitle, 120);
            }
        }


    }
});
