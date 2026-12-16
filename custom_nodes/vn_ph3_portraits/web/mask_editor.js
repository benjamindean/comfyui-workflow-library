const labels = {
    eyes_open: "Open eyes", eyes_closed: "Blink", mouth_closed: "Resting mouth",
    mouth_half_open: "Tiny rounded OO", mouth_open: "Small open", protect: "Protect hair / hands",
};

function canvas(width, height) {
    const element = document.createElement("canvas");
    element.width = width;
    element.height = height;
    return element;
}

function loadImage(url) {
    return new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error("Could not load a portrait or mask. Reopen the editor."));
        image.src = url;
    });
}

export async function openSpriteMaskEditor({ take, request, imageUrl, queueExport }) {
    const info = await request("/vn-ph3/sprite-masks/prepare", { take_folder: take });
    const [width, height] = info.size;
    const masks = new Map();
    const portraits = new Map();
    const history = [];
    const future = [];
    let state = "eyes_open", mode = "paint", zoom = 1, dirty = false, drawing = false, lastPoint;
    let revision = info.revision, busy = false, ready = false;
    const dialog = document.createElement("dialog");
    dialog.className = "ph3-mask-editor";
    dialog.setAttribute("aria-label", "Sprite export masks");
    dialog.innerHTML = `
      <style>
        .ph3-mask-editor { width:min(1400px,94vw); height:90vh; padding:18px; box-sizing:border-box; border:1px solid #555567; border-radius:12px; background:#19191f; color:#eee; font:14px system-ui; }
        .ph3-mask-editor::backdrop { background:#000b; }
        .ph3-mask-editor .layout { height:100%; display:grid; grid-template-rows:auto auto auto minmax(100px,1fr) auto; gap:12px; }
        .ph3-mask-editor h2 { margin:0 0 4px; font-size:20px; }
        .ph3-mask-editor p { margin:4px 0; color:#b9b9c8; }
        .ph3-mask-editor .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
        .ph3-mask-editor button, .ph3-mask-editor input { font:inherit; }
        .ph3-mask-editor button { border:1px solid #555565; border-radius:6px; padding:7px 11px; background:#30303c; color:#eee; cursor:pointer; }
        .ph3-mask-editor button[aria-pressed=true] { background:#584b91; border-color:#aa96e8; }
        .ph3-mask-editor button.primary { background:#64519e; }
        .ph3-mask-editor button:disabled { opacity:.45; cursor:wait; }
        .ph3-mask-editor .viewport { overflow:auto; background:repeating-conic-gradient(#333 0% 25%,#444 0% 50%) 0/24px 24px; border:1px solid #555; }
        .ph3-mask-editor canvas { display:block; touch-action:none; cursor:crosshair; }
        .ph3-mask-editor .status { flex:1; min-width:160px; color:#c9c3e4; }
        .ph3-mask-editor .take { font-size:12px; overflow-wrap:anywhere; }
      </style>
      <div class="layout">
        <header><h2>Sprite export masks</h2>
          <p>Paint the feature to keep. Erase skin fragments and stray marks. Use Protect to keep overlapping hair or hands on the body.</p>
          <p class="take"></p></header>
        <div class="row tabs" role="tablist" aria-label="Facial states"></div>
        <div class="row tools">
          <button data-action="paint" aria-pressed="true">Paint</button><button data-action="erase" aria-pressed="false">Erase</button>
          <label>Brush <input data-tool="brush" type="range" min="1" max="256" value="16" aria-label="Brush size"> <span class="brush-value">16 px</span></label>
          <button data-action="undo">Undo</button><button data-action="redo">Redo</button>
          <label>Zoom <input data-tool="zoom" type="range" min="10" max="400" value="100" aria-label="Zoom"></label><button data-action="face">Focus features</button><button data-action="fit">Whole portrait</button>
          <label><input data-tool="cutout" type="checkbox"> Show cutout</label>
        </div>
        <div class="viewport" tabindex="0" aria-label="Paint mask on the portrait"></div>
        <footer class="row"><span class="status" role="status">Loading masks…</span><button data-action="close">Close</button>
          <button data-action="save">Save masks</button><button class="primary" data-action="export">Save and export</button></footer>
      </div>`;
    const viewport = dialog.querySelector(".viewport");
    const view = canvas(width, height);
    const overlay = canvas(width, height);
    const composite = canvas(width, height);
    const status = dialog.querySelector(".status");
    const brush = dialog.querySelector('[data-tool="brush"]');
    const zoomInput = dialog.querySelector('[data-tool="zoom"]');
    const cutout = dialog.querySelector('[data-tool="cutout"]');
    viewport.append(view);
    dialog.querySelector(".take").textContent = `${info.take_folder} · ${width} × ${height} · original canvas preserved`;
    document.body.append(dialog);
    dialog.showModal();

    const url = (name, kind) => imageUrl("/vn-ph3/sprite-masks/image?" + new URLSearchParams({
        take_folder: info.take_folder, state: name, kind, revision: String(revision),
    }));
    const maskContext = () => masks.get(state).getContext("2d", { willReadFrequently: true });
    const getPortrait = async (name) => {
        if (!portraits.has(name)) portraits.set(name, await loadImage(url(name, "portrait")));
        return portraits.get(name);
    };
    const effectiveMask = () => {
        const data = maskContext().getImageData(0, 0, width, height);
        const protect = masks.get("protect").getContext("2d").getImageData(0, 0, width, height).data;
        for (let i = 0; i < data.data.length; i += 4) {
            const amount = state !== "protect" && protect[i] > 0 ? 0 : data.data[i];
            data.data[i] = state === "protect" ? 66 : 165;
            data.data[i + 1] = state === "protect" ? 166 : 106;
            data.data[i + 2] = 240;
            data.data[i + 3] = amount;
        }
        return data;
    };
    const render = () => {
        if (!portraits.has(state) || !masks.has(state)) return;
        const context = view.getContext("2d");
        context.clearRect(0, 0, width, height);
        const data = effectiveMask();
        overlay.getContext("2d").putImageData(data, 0, 0);
        if (cutout.checked && state !== "protect") {
            const combined = composite.getContext("2d");
            combined.clearRect(0, 0, width, height);
            combined.drawImage(portraits.get(state), 0, 0);
            combined.globalCompositeOperation = "destination-in";
            combined.drawImage(overlay, 0, 0);
            combined.globalCompositeOperation = "source-over";
            context.drawImage(composite, 0, 0);
        } else {
            context.drawImage(portraits.get(state), 0, 0);
            context.globalAlpha = .5;
            context.drawImage(overlay, 0, 0);
            context.globalAlpha = 1;
        }
    };
    const resize = () => { view.style.width = `${width * zoom}px`; view.style.height = `${height * zoom}px`; };
    const fit = () => {
        zoom = Math.min((viewport.clientWidth - 4) / width, (viewport.clientHeight - 4) / height, 1);
        zoomInput.value = String(Math.round(zoom * 100)); resize();
    };
    const focusFeatures = () => {
        let left = width, top = height, right = 0, bottom = 0;
        for (const [name, mask] of masks) {
            if (name === "protect") continue;
            const pixels = mask.getContext("2d").getImageData(0, 0, width, height).data;
            for (let i = 0; i < pixels.length; i += 4) {
                if (!pixels[i]) continue;
                const x = (i / 4) % width, y = Math.floor(i / 4 / width);
                left = Math.min(left, x); right = Math.max(right, x);
                top = Math.min(top, y); bottom = Math.max(bottom, y);
            }
        }
        if (right <= left || bottom <= top) { fit(); return; }
        zoom = Math.min(4, viewport.clientWidth / (right - left + 1) * .8,
                        viewport.clientHeight / (bottom - top + 1) * .8);
        zoomInput.value = String(Math.round(zoom * 100)); resize();
        viewport.scrollLeft = Math.max(0, (left + right) * zoom / 2 - viewport.clientWidth / 2);
        viewport.scrollTop = Math.max(0, (top + bottom) * zoom / 2 - viewport.clientHeight / 2);
    };
    const choose = async (name) => {
        state = name;
        dialog.querySelectorAll("[data-state]").forEach(button => button.setAttribute("aria-selected", String(button.dataset.state === state)));
        await getPortrait(name); render();
    };
    const remember = () => {
        history.push({ state, data: maskContext().getImageData(0, 0, width, height) });
        if (history.length > 8) history.shift();
        future.length = 0;
    };
    const restore = async (from, to) => {
        if (!from.length || busy) return;
        const item = from.pop();
        to.push({ state: item.state, data: masks.get(item.state).getContext("2d").getImageData(0, 0, width, height) });
        masks.get(item.state).getContext("2d").putImageData(item.data, 0, 0);
        dirty = true; await choose(item.state); status.textContent = "Unsaved mask changes";
    };
    const point = event => {
        const rect = view.getBoundingClientRect();
        return { x: (event.clientX - rect.left) * width / rect.width, y: (event.clientY - rect.top) * height / rect.height };
    };
    const stroke = (start, end) => {
        const context = maskContext();
        context.strokeStyle = mode === "paint" ? "white" : "black";
        context.fillStyle = context.strokeStyle;
        context.lineWidth = Number(brush.value); context.lineCap = "round"; context.lineJoin = "round";
        context.beginPath(); context.moveTo(start.x, start.y); context.lineTo(end.x, end.y); context.stroke();
        if (start.x === end.x && start.y === end.y) {
            context.beginPath(); context.arc(start.x, start.y, Number(brush.value) / 2, 0, Math.PI * 2); context.fill();
        }
        dirty = true; render();
    };
    view.addEventListener("pointerdown", event => {
        if (event.button !== 0 || busy || !ready) return;
        event.preventDefault(); remember(); drawing = true; lastPoint = point(event);
        view.setPointerCapture(event.pointerId); stroke(lastPoint, lastPoint);
    });
    view.addEventListener("pointermove", event => {
        if (!drawing) return;
        const next = point(event); stroke(lastPoint, next); lastPoint = next;
    });
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
        view.addEventListener(event, () => { drawing = false; status.textContent = dirty ? "Unsaved mask changes" : "Masks saved"; });
    }
    brush.addEventListener("input", () => { dialog.querySelector(".brush-value").textContent = `${brush.value} px`; });
    zoomInput.addEventListener("input", () => { zoom = Number(zoomInput.value) / 100; resize(); });
    cutout.addEventListener("change", render);
    for (const name of info.states) {
        const button = document.createElement("button");
        button.textContent = labels[name]; button.dataset.state = name; button.setAttribute("role", "tab");
        button.onclick = () => { if (!busy) choose(name).catch(error => status.textContent = error.message); };
        dialog.querySelector(".tabs").append(button);
    }
    const save = async (exportNow) => {
        if (busy) return;
        busy = true;
        dialog.querySelectorAll("button").forEach(button => button.disabled = true);
        status.textContent = "Saving masks…";
        try {
            if (dirty) {
                const result = await request("/vn-ph3/sprite-masks/save", {
                    take_folder: info.take_folder, revision,
                    masks: Object.fromEntries([...masks].map(([name, image]) => [name, image.toDataURL("image/png")])),
                });
                revision = result.revision; dirty = false;
            }
            if (exportNow) { await queueExport(info.take_folder); status.textContent = "Saved. Sprite export queued in ComfyUI."; }
            else status.textContent = "Masks saved. Previous revisions are backed up.";
        } catch (error) { status.textContent = error.message; }
        finally { busy = false; dialog.querySelectorAll("button").forEach(button => button.disabled = false); }
    };
    const close = () => {
        if (busy) return;
        if (dirty && !window.confirm("Close without saving these mask changes?")) return;
        dialog.close(); dialog.remove();
    };
    dialog.addEventListener("cancel", event => { event.preventDefault(); close(); });
    dialog.addEventListener("keydown", event => {
        event.stopPropagation();
        if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
            event.preventDefault(); restore(event.shiftKey ? future : history, event.shiftKey ? history : future);
        } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y") {
            event.preventDefault(); restore(future, history);
        }
    });
    dialog.querySelectorAll("[data-action]").forEach(button => button.onclick = () => {
        const action = button.dataset.action;
        if (action === "paint" || action === "erase") {
            mode = action;
            dialog.querySelector('[data-action="paint"]').setAttribute("aria-pressed", String(mode === "paint"));
            dialog.querySelector('[data-action="erase"]').setAttribute("aria-pressed", String(mode === "erase"));
        } else if (action === "undo") restore(history, future);
        else if (action === "redo") restore(future, history);
        else if (action === "fit") fit();
        else if (action === "face") focusFeatures();
        else if (action === "save") save(false);
        else if (action === "export") save(true);
        else if (action === "close") close();
    });
    try {
        await Promise.all(info.states.map(async name => {
            const mask = canvas(width, height);
            mask.getContext("2d").drawImage(await loadImage(url(name, "mask")), 0, 0);
            masks.set(name, mask);
        }));
        await choose(state); focusFeatures(); ready = true;
        status.textContent = info.selection === "painted masks"
            ? "Saved masks loaded. Refine any state or export again."
            : "Draft masks ready. Refine any state, then Save and export.";
    } catch (error) { status.textContent = error.message; }
    return dialog;
}
