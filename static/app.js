const state = { papers: [], selected: new Set(), sessionId: null, busy: false };
const byId = (id) => document.getElementById(id);

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { message = (await response.json()).detail || message; } catch (_) {}
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}

function updateSelection() {
  const count = state.selected.size;
  byId("question").disabled = count === 0 || state.busy;
  byId("send").disabled = count === 0 || state.busy;
  byId("selection-label").textContent = count
    ? `${count} paper${count === 1 ? "" : "s"} selected`
    : "Select at least one paper to begin";
}

function renderPapers() {
  const list = byId("paper-list");
  list.replaceChildren();
  byId("paper-count").textContent = `${state.papers.length} paper${state.papers.length === 1 ? "" : "s"}`;
  for (const paper of state.papers) {
    const card = document.createElement("label");
    card.className = "paper-card";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = state.selected.has(paper.id);
    checkbox.addEventListener("change", () => {
      checkbox.checked ? state.selected.add(paper.id) : state.selected.delete(paper.id);
      state.sessionId = null;
      updateSelection();
    });
    const details = document.createElement("span");
    const name = document.createElement("span");
    name.className = "paper-name";
    name.textContent = paper.title;
    const meta = document.createElement("span");
    meta.className = "paper-meta";
    meta.textContent = [paper.year, `${paper.pages} pages`, `${paper.chunks} chunks`].filter(Boolean).join(" · ");
    details.append(name, meta);
    const actions = document.createElement("span");
    actions.className = "paper-actions";
    const open = document.createElement("button");
    open.type = "button";
    open.className = "icon-button";
    open.title = "Open PDF";
    open.textContent = "↗";
    open.addEventListener("click", (event) => {
      event.preventDefault();
      window.open(`/api/papers/${paper.id}/file`, "_blank", "noopener");
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "icon-button";
    remove.title = "Delete paper";
    remove.textContent = "×";
    remove.addEventListener("click", async (event) => {
      event.preventDefault();
      if (!confirm(`Delete “${paper.title}”?`)) return;
      try {
        await api(`/api/papers/${paper.id}`, { method: "DELETE" });
        state.selected.delete(paper.id);
        state.sessionId = null;
        await loadPapers();
      } catch (error) { showStatus(error.message, true); }
    });
    actions.append(open, remove);
    card.append(checkbox, details, actions);
    list.append(card);
  }
  updateSelection();
}

async function loadPapers() {
  state.papers = await api("/api/papers");
  renderPapers();
}

function showStatus(message, error = false) {
  const status = byId("upload-status");
  status.textContent = message;
  status.classList.toggle("error", error);
}

async function upload(files) {
  for (const file of files) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      showStatus(`${file.name} is not a PDF.`, true);
      continue;
    }
    const body = new FormData();
    body.append("file", file);
    showStatus(`Parsing and indexing ${file.name}…`);
    try {
      const paper = await api("/api/papers", { method: "POST", body });
      state.selected.add(paper.id);
      showStatus(`Added ${paper.title}`);
      await loadPapers();
    } catch (error) { showStatus(error.message, true); }
  }
}

function appendMessage(role, text, sources = []) {
  byId("empty-state").hidden = true;
  const message = document.createElement("article");
  message.className = `message ${role}`;
  const answer = document.createElement("div");
  answer.className = "answer";
  answer.textContent = text;
  message.append(answer);
  if (sources.length) {
    const container = document.createElement("div");
    container.className = "sources";
    for (const source of sources) {
      const item = document.createElement("details");
      item.className = "source";
      const heading = document.createElement("summary");
      const pages = source.page_start
        ? ` · p. ${source.page_start}${source.page_end && source.page_end !== source.page_start ? `–${source.page_end}` : ""}`
        : "";
      heading.textContent = `${source.id} · ${source.title}${source.section ? ` · ${source.section}` : ""}${pages}`;
      const excerpt = document.createElement("p");
      excerpt.textContent = source.text;
      item.append(heading, excerpt);
      container.append(item);
    }
    message.append(container);
  }
  byId("conversation").append(message);
  message.scrollIntoView({ behavior: "smooth", block: "end" });
  return message;
}

async function ask(question) {
  if (!question.trim() || !state.selected.size || state.busy) return;
  appendMessage("user", question.trim());
  const loading = appendMessage("assistant loading", "Reading the selected evidence…");
  state.busy = true;
  updateSelection();
  try {
    const result = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, paper_ids: [...state.selected], session_id: state.sessionId }),
    });
    state.sessionId = result.session_id;
    loading.remove();
    appendMessage("assistant", result.answer, result.sources);
  } catch (error) {
    loading.querySelector(".answer").textContent = error.message;
    loading.classList.remove("loading");
  } finally {
    state.busy = false;
    updateSelection();
    byId("question").focus();
  }
}

const dropZone = byId("drop-zone");
for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.add("dragging"); });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => { event.preventDefault(); dropZone.classList.remove("dragging"); });
}
dropZone.addEventListener("drop", (event) => upload(event.dataTransfer.files));
byId("file-input").addEventListener("change", (event) => upload(event.target.files));
byId("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = byId("question");
  ask(question.value);
  question.value = "";
});
byId("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); byId("chat-form").requestSubmit(); }
});
document.querySelectorAll("[data-prompt]").forEach((button) => button.addEventListener("click", () => {
  byId("question").value = button.dataset.prompt;
  byId("question").focus();
}));

loadPapers().catch((error) => showStatus(error.message, true));
