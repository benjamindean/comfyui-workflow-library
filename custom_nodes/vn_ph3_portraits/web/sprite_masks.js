import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { openSpriteMaskEditor } from "./mask_editor.js";

async function request(path, body) {
    const response = await api.fetchApi(path, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not update the export masks.");
    return result;
}

app.registerExtension({
    name: "VN.PH3.SpriteMasks",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "VNPH3ExtractPoseLockedTake") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const button = this.addWidget("button", "Edit export masks", null, async () => {
                const input = this.inputs?.find(input => input.name === "take_folder");
                const selected = this.widgets?.find(widget => widget.name === "take_folder")?.value;
                const take = input?.link != null ? this.properties?.sprite_mask_take : selected;
                if (!take) { window.alert("Run workflow 03 once, then edit the masks for its saved take."); return; }
                try {
                    await openSpriteMaskEditor({
                        take, request, imageUrl: path => api.apiURL(path),
                        queueExport: async exactTake => {
                            const id = String(this.id);
                            await request("/prompt", {
                                client_id: api.clientId,
                                prompt: { [id]: { class_type: "VNPH3ExtractPoseLockedTake", inputs: {
                                    take_folder: exactTake, sprite_mode: "clean masks",
                                    output_prefix: this.widgets?.find(widget => widget.name === "output_prefix")?.value || "PH3_Portraits/ExtractedFaceLayers",
                                    preview_size: Number(this.widgets?.find(widget => widget.name === "preview_size")?.value || 250),
                                } } },
                                extra_data: { extra_pnginfo: { workflow: app.graph.serialize() } },
                            });
                        },
                    });
                } catch (error) { window.alert(error.message); }
            }, { serialize: false });
            button.serialize = false;
            return result;
        };
        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = executed?.apply(this, arguments);
            const take = message?.sprite_mask_take?.[0];
            if (take) { this.properties ||= {}; this.properties.sprite_mask_take = take; }
            return result;
        };
    },
});
