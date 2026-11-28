"use strict";
const $ = (s) => document.querySelector(s);
const state = {
  scope: "all",
  history: false,
  rows: [],
  selected: null,
  generation: 0,
  view: 0,
  photo: null,
  replaces: null,
};
const date = (s) =>
  new Date(s * 1000).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
function el(tag, text, cls) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}
async function api(path, data) {
  const res = await fetch(
    path,
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  const result = await res.json();
  if (!res.ok) throw Error(result.error || "Request failed");
  return result;
}
function run(task) {
  $("#status").textContent = "";
  task().catch((e) => {
    $("#status").textContent = e.message;
  });
}
function fileData(file) {
  return new Promise((resolve, reject) => {
    if (file.size > 12 * 1024 * 1024) {
      reject(Error("Choose an image under 12 MiB."));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(Error("Could not read this file."));
    reader.readAsDataURL(file);
  });
}
async function refresh(prefer, append = false) {
  const generation = ++state.generation;
  const params = new URLSearchParams({
    q: $("#q").value,
    scope: state.scope,
    history: state.history ? "1" : "0",
    revisions: state.history ? "1" : "0",
    limit: "40",
    offset: append ? String(state.rows.length) : "0",
  });
  let rows = state.photo
    ? await api("/api/similar", { image_b64: state.photo })
    : await api("/api/notes?" + params);
  if (generation !== state.generation) return;
  $("#more").hidden = Boolean(state.photo) || rows.length < 40;
  if (append) rows = state.rows.concat(rows);
  state.rows = rows;
  const selected = rows.find((r) => r.id === prefer) || rows[0];
  renderList(selected?.id);
  if (selected) await inspect(selected);
  else {
    state.selected = null;
    state.view++;
    $("#detail").replaceChildren(
      el(
        "p",
        state.history
          ? "Corrections appear here with their original sources."
          : "No matching memories. Try another search or add a source.",
        "empty",
      ),
    );
  }
}
function renderList(id) {
  const list = $("#list");
  list.replaceChildren();
  $("#count").textContent = String(state.rows.length);
  $("#listlabel").textContent = state.history ? "Revision entries" : "Memories";
  for (const item of state.rows) {
    const b = el("button", undefined, "entry");
    b.setAttribute("aria-current", String(item.id === id));
    const info = el("span", undefined, "entrytop");
    info.append(
      el("span", undefined, "indicator" + (item.image ? " image" : "")),
      el(
        "span",
        item.image ? "Image" : item.role === "owner" ? "My words" : "Reference",
      ),
      el("time", date(item.at)),
    );
    b.append(info, el("strong", item.title), el("small", item.quote));
    b.onclick = () =>
      run(async () => {
        renderList(item.id);
        await inspect(item);
      });
    list.append(b);
  }
}
async function inspect(item) {
  const serial = ++state.view;
  state.selected = item;
  const detail = $("#detail"),
    top = el("div", undefined, "sheet"),
    identity = el("div", undefined, "identity");
  identity.append(
    el(
      "span",
      item.image
        ? "Image memory"
        : item.role === "owner"
          ? "My words"
          : "Reference",
      "type",
    ),
    el("span", item.replaced_by ? "Superseded" : "Current", "state"),
  );
  top.append(
    identity,
    el("h2", item.title),
    el("div", item.source + " · " + date(item.at), "meta"),
  );
  detail.replaceChildren(top);
  const url = "/api/notes/" + item.id + "/image";
  if (item.image) {
    const plate = el("div", undefined, "plate"),
      image = el("img");
    image.src = url;
    image.alt = item.quote;
    plate.append(image);
    detail.append(plate);
  }
  const body = el("div", undefined, "sheet");
  detail.append(body);
  body.append(
    el(
      "div",
      item.role === "owner" ? "Quoted from source" : "Source excerpt",
      "label",
    ),
    el("blockquote", item.quote, "quote"),
  );
  if (item.context !== item.quote) {
    const more = el("details");
    more.append(
      el("summary", "Read source context"),
      el("p", item.context, "context"),
    );
    body.append(more);
  }
  const actions = el("div", undefined, "actions");
  body.append(actions);
  if (item.image) {
    const a = el("a", "Download original");
    a.href = url;
    a.download = item.title;
    a.setAttribute("download", item.title);
    actions.append(a);
  }
  if (!item.replaced_by) {
    const b = el("button", "Revise memory");
    b.onclick = () => editor(item);
    actions.append(b);
  }
  if (item.parent || item.replaced_by) {
    const chain = await api("/api/notes/" + item.id + "/history");
    if (serial !== state.view) return;
    const timeline = el("div", undefined, "timeline");
    timeline.append(el("span", "Revision history", "label"));
    for (const record of chain) {
      const b = el("button", date(record.at) + " · " + record.quote);
      b.onclick = () =>
        run(async () => {
          renderList(record.id);
          await inspect(record);
        });
      timeline.append(b);
    }
    body.append(timeline);
  }
}
function filters(scope) {
  state.scope = scope;
  document
    .querySelectorAll("[data-scope]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.scope === scope)),
    );
}
function setView(history) {
  state.history = history;
  state.photo = null;
  $("#similar").value = "";
  $("#q").value = "";
  $("#lib").setAttribute("aria-pressed", String(!history));
  $("#log").setAttribute("aria-pressed", String(history));
  filters("all");
  run(() => refresh());
}
function editor(item) {
  const form = $("#save");
  form.reset();
  state.replaces = item?.id || null;
  $("#formtitle").textContent = item ? "Revise memory" : "Add memory";
  $("#error").textContent = "";
  form.elements.role.disabled = Boolean(item);
  if (item) {
    form.elements.title.value = item.title;
    form.elements.source.value = item.source;
    form.elements.role.value = item.role;
  }
  $("#editor").showModal();
  form.elements.title.focus();
}
$("#save").onsubmit = async (event) => {
  event.preventDefault();
  const f = event.currentTarget,
    button = $("#submit");
  button.disabled = true;
  $("#error").textContent = "";
  try {
    const data = {
      title: f.elements.title.value,
      quote: f.elements.quote.value,
      source: f.elements.source.value,
      role: f.elements.role.value,
    };
    if (f.elements.context.value) data.context = f.elements.context.value;
    if (state.replaces) data.replaces = state.replaces;
    if (f.elements.image.files[0])
      data.image_b64 = await fileData(f.elements.image.files[0]);
    const saved = await api("/api/notes", data);
    $("#editor").close();
    $("#q").value = "";
    state.history = false;
    state.photo = null;
    filters("all");
    $("#lib").setAttribute("aria-pressed", "true");
    $("#log").setAttribute("aria-pressed", "false");
    await refresh(saved.id);
  } catch (e) {
    $("#error").textContent = e.message;
  } finally {
    button.disabled = false;
  }
};
$("#drop").ondragover = (e) => e.preventDefault();
$("#drop").ondrop = (e) => {
  e.preventDefault();
  $("#save").elements.image.files = e.dataTransfer.files;
};
$("#more").onclick = () => run(() => refresh(state.selected?.id, true));
$("#lib").onclick = () => setView(false);
$("#log").onclick = () => setView(true);
$("#add").onclick = () => editor();
$("#close").onclick = () => $("#editor").close();
for (const b of document.querySelectorAll("[data-scope]"))
  b.onclick = () => {
    state.photo = null;
    $("#similar").value = "";
    filters(b.dataset.scope);
    run(() => refresh());
  };
let timer;
$("#q").oninput = () => {
  state.photo = null;
  $("#similar").value = "";
  state.generation++;
  clearTimeout(timer);
  timer = setTimeout(() => run(() => refresh()), 130);
};
$("#search").onsubmit = (e) => {
  e.preventDefault();
  clearTimeout(timer);
  run(() => refresh());
};
$("#similar").onchange = () =>
  run(async () => {
    const file = $("#similar").files[0];
    if (!file) return;
    setView(false);
    filters("images");
    $("#q").value = "";
    state.photo = await fileData(file);
    await refresh();
  });
document.addEventListener("keydown", (e) => {
  if (
    e.key === "/" &&
    !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName) &&
    !$("#editor").open
  ) {
    e.preventDefault();
    $("#q").focus();
  }
});
run(async () => {
  const info = await api("/api/info");
  $("#engine").textContent = info.gpu
    ? `${info.engine} · ${info.gpu.device}`
    : info.engine;
  if (info.gpu) {
    $("#engine").title = `${info.gpu.encoder} (${info.gpu.activation_packer}) · ${info.gpu.reranker} (${info.gpu.rerank_device})`;
  }
  if (info.demo) {
    $("#heading").textContent = "Mission notebook";
    $("#sub").textContent =
      "Decisions, source quotes, and photographs for the flight issue.";
  }
  await refresh();
});
