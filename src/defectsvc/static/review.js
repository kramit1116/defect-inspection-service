import { CLASSES, H, W, area, decodeRle, encodeRle, stroke } from "./masks.js";
const COLOURS = {
    defect_a: [230, 159, 0],
    defect_b: [86, 180, 233],
    defect_c: [0, 158, 115],
    defect_d: [213, 94, 0],
};
const MAX_UNDO = 40;
const $ = (id) => {
    const el = document.getElementById(id);
    if (!el)
        throw new Error(`missing #${id}`);
    return el;
};
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const scroller = $("scroller");
const statusEl = $("status");
const emptyEl = $("empty");
const workEl = $("work");
const authEl = $("auth");
const store = {
    get(k) {
        try {
            return sessionStorage.getItem(k) ?? "";
        }
        catch {
            return "";
        }
    },
    set(k, v) {
        try {
            sessionStorage.setItem(k, v);
        }
        catch {
            /* private window: the value just is not remembered */
        }
    },
};
let token = store.get("token");
let image = null;
let current = null;
let masks = {};
let active = "defect_a";
let tool = "brush";
let radius = 4;
let visible = { defect_a: true, defect_b: true, defect_c: true, defect_d: true };
let zoom = "fit";
let undo = [];
let redo = [];
let dirty = false;
let cursor = { x: W / 2, y: H / 2 };
let dragMode = false;
let drawing = false;
let last = { x: 0, y: 0 };
function say(msg, kind = "info") {
    statusEl.textContent = msg;
    statusEl.dataset.kind = kind;
}
async function api(path, init = {}) {
    const res = await fetch(path, { ...init, headers: { ...(init.headers ?? {}), Authorization: `Bearer ${token}` } });
    if (res.status === 401) {
        showAuth("The token was not accepted.");
        throw new Error("unauthorised");
    }
    if (!res.ok) {
        let detail = res.statusText;
        try {
            detail = (await res.json()).detail ?? detail;
        }
        catch {
            /* not json */
        }
        throw new Error(`${res.status}: ${detail}`);
    }
    return (await res.json());
}
function showAuth(msg = "") {
    authEl.hidden = false;
    workEl.hidden = true;
    emptyEl.hidden = true;
    $("auth-msg").textContent = msg;
    $("token").focus();
}
function render() {
    if (!image)
        return;
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(image, 0, 0, W, H);
    const over = ctx.getImageData(0, 0, W, H);
    for (const cls of CLASSES) {
        if (!visible[cls])
            continue;
        const [r, g, b] = COLOURS[cls];
        const m = masks[cls];
        for (let i = 0; i < m.length; i++) {
            if (!m[i])
                continue;
            const p = i * 4;
            over.data[p] = (over.data[p] * 0.45 + r * 0.55) | 0;
            over.data[p + 1] = (over.data[p + 1] * 0.45 + g * 0.55) | 0;
            over.data[p + 2] = (over.data[p + 2] * 0.45 + b * 0.55) | 0;
        }
    }
    ctx.putImageData(over, 0, 0);
    // brush outline and keyboard cursor
    ctx.save();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#fff";
    ctx.shadowColor = "#000";
    ctx.shadowBlur = 2;
    ctx.beginPath();
    ctx.arc(cursor.x, cursor.y, radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    for (const cls of CLASSES) {
        $(`area-${cls}`).textContent = `${area(masks[cls]).toLocaleString("en")} px`;
    }
}
function applyZoom() {
    canvas.style.width = zoom === "fit" ? "100%" : `${W * Number(zoom)}px`;
    scroller.dataset.zoom = zoom;
}
function point(ev) {
    const r = canvas.getBoundingClientRect();
    return { x: ((ev.clientX - r.left) / r.width) * W, y: ((ev.clientY - r.top) / r.height) * H };
}
function pushUndo(cls) {
    undo.push({ cls, data: masks[cls].slice() });
    if (undo.length > MAX_UNDO)
        undo.shift();
    redo = [];
}
function paintAt(x0, y0, x1, y1) {
    stroke(masks[active], x0, y0, x1, y1, radius, tool === "brush" ? 1 : 0);
    dirty = true;
    updateButtons();
    render();
}
canvas.addEventListener("pointerdown", (ev) => {
    if (!current)
        return;
    canvas.focus();
    canvas.setPointerCapture(ev.pointerId);
    pushUndo(active);
    drawing = true;
    const p = point(ev);
    cursor = p;
    last = p;
    paintAt(p.x, p.y, p.x, p.y);
});
canvas.addEventListener("pointermove", (ev) => {
    const p = point(ev);
    cursor = p;
    if (drawing) {
        paintAt(last.x, last.y, p.x, p.y);
        last = p;
    }
    else {
        render();
    }
});
const endStroke = () => {
    drawing = false;
};
canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointercancel", endStroke);
function setActive(cls) {
    active = cls;
    for (const c of CLASSES) {
        const b = $(`cls-${c}`);
        b.setAttribute("aria-pressed", String(c === cls));
    }
}
function setTool(t) {
    tool = t;
    $("tool-brush").setAttribute("aria-pressed", String(t === "brush"));
    $("tool-eraser").setAttribute("aria-pressed", String(t === "eraser"));
}
function setRadius(r) {
    radius = Math.max(1, Math.min(40, r));
    $("size").value = String(radius);
    $("size-out").textContent = `${radius} px`;
    render();
}
function doUndo() {
    const e = undo.pop();
    if (!e)
        return;
    redo.push({ cls: e.cls, data: masks[e.cls].slice() });
    masks[e.cls] = e.data;
    dirty = true;
    updateButtons();
    render();
}
function doRedo() {
    const e = redo.pop();
    if (!e)
        return;
    undo.push({ cls: e.cls, data: masks[e.cls].slice() });
    masks[e.cls] = e.data;
    updateButtons();
    render();
}
function updateButtons() {
    $("undo").disabled = undo.length === 0;
    $("redo").disabled = redo.length === 0;
    $("save").disabled = !current || !dirty;
    $("accept").disabled = !current || dirty;
}
function setCounts(c) {
    $("counts").textContent =
        `${c.queued ?? 0} waiting · ${c.accepted ?? 0} accepted · ${c.corrected ?? 0} corrected · ${c.skipped ?? 0} skipped`;
}
async function loadImage(id) {
    const res = await fetch(`/review/v1/items/${id}/image`, { headers: { Authorization: `Bearer ${token}` } });
    if (!res.ok)
        throw new Error(`image: ${res.status}`);
    const url = URL.createObjectURL(await res.blob());
    const img = new Image();
    img.src = url;
    await img.decode();
    URL.revokeObjectURL(url);
    return img;
}
async function loadNext() {
    say("Loading…");
    workEl.setAttribute("aria-busy", "true");
    try {
        const n = await api("/review/v1/next");
        setCounts(n.counts);
        $("demo-banner").hidden = !n.demo_model;
        if (!n.item) {
            current = null;
            workEl.hidden = true;
            emptyEl.hidden = false;
            say("");
            return;
        }
        emptyEl.hidden = true;
        authEl.hidden = true;
        workEl.hidden = false;
        current = n.item;
        image = await loadImage(n.item.id);
        for (const c of CLASSES)
            masks[c] = decodeRle(n.item.original[c]);
        undo = [];
        redo = [];
        dirty = false;
        $("meta").textContent = `Model ${n.item.model} · uncertainty ${n.item.uncertainty.toFixed(2)} · image ${n.item.id.slice(0, 10)}`;
        applyZoom();
        updateButtons();
        render();
        say("");
    }
    catch (e) {
        if (e.message !== "unauthorised")
            say(`Could not load the next image. ${e.message}`, "error");
    }
    finally {
        workEl.removeAttribute("aria-busy");
    }
}
async function decide(status) {
    if (!current)
        return;
    const name = $("labeller").value.trim();
    if (!name) {
        say("Enter your name first, so the decision can be traced.", "error");
        $("labeller").focus();
        return;
    }
    store.set("labeller", name);
    const body = { status, labeller: name };
    if (status === "corrected") {
        body.masks = Object.fromEntries(CLASSES.map((c) => [c, encodeRle(masks[c])]));
    }
    try {
        await api(`/review/v1/items/${current.id}/decision`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        await loadNext();
        say(status === "skipped" ? "Skipped." : "Saved.");
    }
    catch (e) {
        if (e.message !== "unauthorised")
            say(`Not saved. ${e.message}`, "error");
    }
}
for (const c of CLASSES) {
    $(`cls-${c}`).addEventListener("click", () => setActive(c));
    $(`vis-${c}`).addEventListener("change", (ev) => {
        visible[c] = ev.target.checked;
        render();
    });
}
$("tool-brush").addEventListener("click", () => setTool("brush"));
$("tool-eraser").addEventListener("click", () => setTool("eraser"));
$("size").addEventListener("input", (ev) => setRadius(Number(ev.target.value)));
$("zoom").addEventListener("change", (ev) => {
    zoom = ev.target.value;
    applyZoom();
});
$("undo").addEventListener("click", doUndo);
$("redo").addEventListener("click", doRedo);
$("accept").addEventListener("click", () => void decide("accepted"));
$("save").addEventListener("click", () => void decide("corrected"));
$("skip").addEventListener("click", () => void decide("skipped"));
$("reload").addEventListener("click", () => void loadNext());
$("snapshot").addEventListener("click", async () => {
    try {
        const s = await api("/review/v1/snapshot", { method: "POST" });
        say(`Snapshot ${s.id} holds ${s.count} reviewed images.`);
    }
    catch (e) {
        if (e.message !== "unauthorised")
            say(`Snapshot failed. ${e.message}`, "error");
    }
});
$("auth-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    token = $("token").value.trim();
    store.set("token", token);
    void loadNext();
});
// Keyboard: the canvas can be edited without a mouse. Arrows move a cursor (Shift = 10 px),
// Space stamps at the cursor, D toggles "paint while moving".
function stampAtCursor() {
    pushUndo(active);
    paintAt(cursor.x, cursor.y, cursor.x, cursor.y);
}
canvas.addEventListener("keydown", (ev) => {
    const step = ev.shiftKey ? 10 : 1;
    const move = {
        ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
    };
    const m = move[ev.key];
    if (m) {
        ev.preventDefault();
        const from = { ...cursor };
        cursor = { x: Math.max(0, Math.min(W - 1, cursor.x + m[0])), y: Math.max(0, Math.min(H - 1, cursor.y + m[1])) };
        if (dragMode)
            paintAt(from.x, from.y, cursor.x, cursor.y);
        else
            render();
    }
    else if (ev.key === " ") {
        ev.preventDefault();
        stampAtCursor();
    }
    else if (ev.key.toLowerCase() === "d") {
        dragMode = !dragMode;
        if (dragMode)
            pushUndo(active);
        say(dragMode ? "Painting while moving: on" : "Painting while moving: off");
    }
});
document.addEventListener("keydown", (ev) => {
    const t = ev.target;
    if (t.tagName === "INPUT" && t.type !== "range" && t.type !== "checkbox")
        return;
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        if (ev.shiftKey)
            doRedo();
        else
            doUndo();
        return;
    }
    if (ev.ctrlKey || ev.metaKey || ev.altKey)
        return;
    if (t.tagName === "BUTTON" && (ev.key === "Enter" || ev.key === " "))
        return;
    const k = ev.key.toLowerCase();
    if (k >= "1" && k <= "4")
        setActive(CLASSES[Number(k) - 1]);
    else if (k === "b")
        setTool("brush");
    else if (k === "e")
        setTool("eraser");
    else if (k === "[")
        setRadius(radius - 1);
    else if (k === "]")
        setRadius(radius + 1);
    else if (k === "a" && !$("accept").disabled)
        void decide("accepted");
    else if (k === "s" && !$("save").disabled)
        void decide("corrected");
    else if (k === "k")
        void decide("skipped");
});
$("labeller").value = store.get("labeller");
setActive("defect_a");
setTool("brush");
setRadius(radius);
if (token)
    void loadNext();
else
    showAuth();
