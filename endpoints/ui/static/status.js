// TabbyAPI status page: live generation jobs, cache statistics and
// throughput, with a view into each generation and a way to cancel it, and
// model loading with a form for the load options. Plain browser JavaScript
// with no build step, like the chat client. Any API key shows the live
// status; the models panel, the inspector and cancelling need the admin key.

import {
  $,
  STORE,
  MODEL_CHANGED_KEY,
  announceModelChange,
  api,
  applyTheme,
  copyText,
  el,
  icon,
  load,
  save,
  settings,
  sseData,
  takeKeyFromLink,
} from "./shared.js";
import {
  derivedMetrics,
  drillTarget,
  fmtAxis,
  fmtCount,
  fmtDuration as fmtDurationShared,
  granularityForSpan,
  intervalCosts,
  intervalLabel,
  intervalSequence,
  intervalTitle,
  niceTicks,
  thinStride,
} from "./usage_chart.js";

const POLL_INTERVAL = 500;
const HIDDEN_POLL_INTERVAL = 5000;
// Displayed rates are averaged over this long, however often the page polls
const RATE_WINDOW_SECONDS = 3;
// The throughput charts show this many seconds
const HISTORY_SECONDS = 300;

const state = {
  permission: null,
  models: [],
  currentModel: null,
  // Full path of the loaded model, and its name in the model list if listed
  modelPath: null,
  loadedName: null,
  selectedModel: null,
  loading: false,
  // Set while a load runs the model's warmup, after the weights
  warmingUp: false,
  // Load option groups from /v1/model/load_options
  schema: null,
  draftModels: [],
  // The load options that apply to configTarget (/v1/model/load_config)
  config: null,
  configTarget: null,
  configError: null,
  status: null,
  // The loaded model's path as the last status poll reported it; undefined before the first poll
  statusModel: undefined,
  // Serialized active LoRAs from the last poll, to notice external switches
  statusLoras: null,
  // Available PEFT adapters (from /v1/loras) and currently active ones
  loras: [],
  activeLoras: [],
  // Local checkbox/scale selections keyed by adapter name
  loraDraft: new Map(),
  loraBusy: false,
  // Throughput samples, {t, gen, prefill} in tokens per second
  history: [],
  lastCounters: null,
  // The job shown in the inspector: {id, text, length, finished, prompt}
  inspect: null,
  // Persistent usage statistics: last fetch, and the selected period/model
  usage: null,
  usageFetchedAt: -Infinity,
  usagePeriod: "lifetime",
  usageModel: "",
  usageCustom: null,
  usageLastCustom: null,
  usageLastPeriod: "lifetime",
  // Chart view: {kind: "period"|"custom"|"drill", period, start, end,
  // granularity, metric, hidden: Set of token series, back: []}
  usageView: null,
  // Collapsible card state, persisted in local storage; default collapsed
  usageExpanded: load("usage-expanded", false),
  // Model breakdown collapses independently of the card; default collapsed
  usageModelsExpanded: load("usage-models-expanded", false),
  usageTodayFetchedAt: -Infinity,
};

// Shared with the chat client, which used to load models itself
let recentModels = load("recent-models", []);
let favoriteModels = load("favorite-models", []);
const view = Object.assign({ onlySet: false, descriptions: false, openGroups: {} }, load("status-view", {}));

// Changes made on this page, per model: { model: {...}, draft_model: {...} }.
// A null value clears an option the model would otherwise inherit, so the
// backend default applies.
const edits = new Map();

// ---------------------------------------------------------------------------
// Formatting

function fmtRate(r) {
  if (r === null || r === undefined) return "–";
  return r >= 100 ? Math.round(r).toLocaleString() : r.toFixed(1);
}

function fmtDuration(seconds) {
  if (seconds === null || seconds === undefined) return "";
  return fmtDurationShared(seconds);
}

function fmtBytes(bytes) {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
}

function pct(part, whole) {
  return whole ? `${Math.round((100 * part) / whole)}%` : "–";
}

function setMessage(text, isError = false) {
  const message = $("model-message");
  message.textContent = text || "";
  message.classList.toggle("error", isError);
}

// ---------------------------------------------------------------------------
// Models

// The model picked in the list, else the filter text taken as a path under
// the model directory
function listTarget() {
  return state.selectedModel || $("model-filter").value.trim() || null;
}

function trimPath(name) {
  return name.replace(/\/+$/, "");
}

// The loaded model's full path ends with its name under the model directory
function matchesLoadedPath(name) {
  const path = state.modelPath;
  const n = trimPath(name);
  return !!path && !!n && (path === n || path.endsWith("/" + n));
}

// Whether a name from the list, the recent paths or the filter is the loaded
// model. A shorter name can match the end of the path by chance (a flat
// "4.0bpw" folder vs "<model>/exl3/4.0bpw"), so the longest listed match wins.
function isLoadedModel(name) {
  if (!state.currentModel) return false;
  if (!state.modelPath) return trimPath(name).split("/").pop() === state.currentModel.id;
  return matchesLoadedPath(name) && (!state.loadedName || trimPath(name).length >= state.loadedName.length);
}

function rememberModel(name) {
  if (state.models.some((m) => m.id === name)) return;
  recentModels = [name, ...recentModels.filter((n) => n !== name)].slice(0, 8);
  save("recent-models", recentModels);
}

function toggleFavorite(name) {
  favoriteModels = favoriteModels.includes(name)
    ? favoriteModels.filter((n) => n !== name)
    : [...favoriteModels, name].sort((a, b) => a.localeCompare(b));
  save("favorite-models", favoriteModels);
  renderModelList();
}

function renderModelInfo() {
  const info = $("model-info");
  const model = state.currentModel;
  $("unload-model").disabled = state.permission !== "admin" || !!state.loading || !model;

  // The top bar names the model for keys that don't see the models panel
  const barModel = $("bar-model");
  barModel.firstElementChild.className = "dot" + (model ? " ok" : "");
  barModel.lastElementChild.textContent = model ? state.loadedName || model.id : "No model loaded";
  barModel.title = state.modelPath || "";

  if (state.loading) {
    const doing = state.warmingUp ? "Warming up" : "Loading";
    info.replaceChildren(el("div", { class: "name loading" }, el("span", { class: "dot busy" }), `${doing} ${state.loading}…`));
    return;
  }
  if (!model) {
    info.replaceChildren(el("div", { class: "muted" }, "No model loaded"));
    return;
  }

  const activeLoras = getActiveLoras();
  const p = model.parameters || {};
  const rows = [
    ["Context", p.max_seq_len?.toLocaleString()],
    ["Cache", p.cache_size && `${p.cache_size.toLocaleString()} tokens (${p.cache_mode})`],
    ["Batch", p.max_batch_size],
    ["Chunk", p.chunk_size],
    ["Template", p.prompt_template],
    ["Vision", p.use_vision ? "yes" : null],
    ["Draft", p.draft?.id],
    ["LoRAs", activeLoras.length ? activeLoras.map((l) => `${l.name} (${l.scaling ?? 1})`).join(", ") : null],
  ].filter(([, v]) => v !== undefined && v !== null && v !== "");

  info.replaceChildren(
    el("div", { class: "name" }, el("span", { class: "dot ok" }), state.loadedName || model.id),
    el("dl", {}, rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))])),
  );
}

// ---------------------------------------------------------------------------
// LoRAs

function getActiveLoras() {
  if (Array.isArray(state.status?.loras)) return state.status.loras;
  return state.activeLoras || [];
}

function setLoraMessage(text, isError = false) {
  const message = $("lora-message");
  if (!message) return;
  message.textContent = text || "";
  message.classList.toggle("error", isError);
}

function syncLoraDraftFromActive() {
  const active = getActiveLoras();
  const activeMap = new Map(active.map((l) => [l.name, l.scaling ?? 1.0]));
  const next = new Map();
  const names = new Set([...state.loras, ...activeMap.keys()]);
  for (const name of names) {
    const isActive = activeMap.has(name);
    const prev = state.loraDraft.get(name);
    next.set(name, {
      checked: isActive,
      scaling: isActive ? activeMap.get(name) : (prev?.scaling ?? 1.0),
    });
  }
  state.loraDraft = next;
}

function renderLoraCard() {
  const list = $("lora-list");
  if (!list) return;
  const admin = state.permission === "admin";
  const hasModel = !!state.currentModel && !state.loading;
  const active = getActiveLoras();
  const activeMap = new Map(active.map((l) => [l.name, l.scaling ?? 1.0]));

  const names = [...new Set([...state.loras, ...activeMap.keys()])].sort((a, b) => a.localeCompare(b));
  for (const name of names) {
    if (!state.loraDraft.has(name)) {
      state.loraDraft.set(name, {
        checked: activeMap.has(name),
        scaling: activeMap.get(name) ?? 1.0,
      });
    }
  }

  function updateLoraButtons() {
    $("unload-loras").disabled = !admin || !hasModel || state.loraBusy || !active.length;
    const selected = [...state.loraDraft.entries()]
      .filter(([n, v]) => names.includes(n) && v.checked)
      .map(([n, v]) => [n, Number(v.scaling)]);
    let changed = selected.length !== active.length;
    if (!changed) {
      for (const [n, s] of selected) {
        if (!activeMap.has(n) || Number(activeMap.get(n)) !== s) {
          changed = true;
          break;
        }
      }
    }
    $("apply-loras").disabled = !admin || !hasModel || state.loraBusy || !names.length || !changed;
  }
  updateLoraButtons();

  list.replaceChildren();
  if (!names.length) {
    list.append(el("p", { class: "muted empty" }, "No LoRA adapters found in the lora directory."));
    return;
  }

  for (const name of names) {
    const entry = state.loraDraft.get(name);
    const isActive = activeMap.has(name);
    const check = el("input", {
      type: "checkbox",
      checked: entry.checked,
      disabled: !hasModel || state.loraBusy,
      "aria-label": `Enable ${name}`,
    });
    check.addEventListener("change", () => {
      entry.checked = check.checked;
      updateLoraButtons();
    });

    const scale = el("input", {
      type: "number",
      class: "lora-scale",
      value: String(entry.scaling),
      step: "0.05",
      title: "LoRA scaling factor",
      "aria-label": `Scaling for ${name}`,
      disabled: !hasModel || state.loraBusy,
    });
    scale.addEventListener("input", () => {
      const parsed = Number(scale.value);
      if (scale.value.trim() !== "" && Number.isFinite(parsed)) {
        entry.scaling = parsed;
        updateLoraButtons();
      }
    });
    scale.addEventListener("change", () => {
      const parsed = Number(scale.value);
      if (scale.value.trim() !== "" && Number.isFinite(parsed)) {
        entry.scaling = parsed;
      } else {
        scale.value = String(entry.scaling);
      }
      updateLoraButtons();
    });

    list.append(
      el(
        "div",
        { class: "lora-row" + (isActive ? " active" : "") },
        el(
          "label",
          { class: "lora-name", title: name },
          check,
          el("span", { class: "dot" + (isActive ? " ok" : "") }),
          el("span", { class: "lora-label" }, name),
        ),
        scale,
      ),
    );
  }
}

async function refreshLoras() {
  if (state.permission !== "admin") return;
  try {
    const data = await (await api("/v1/loras")).json();
    state.loras = (data.data || []).map((l) => l.id).sort((a, b) => a.localeCompare(b));
  } catch (e) {
    state.loras = [];
    setLoraMessage(e.message, true);
  }
  if (state.currentModel) {
    try {
      const activeData = await (await api("/v1/lora")).json();
      state.activeLoras = (activeData.data || []).map((l) => ({ name: l.id, scaling: l.scaling ?? 1.0 }));
    } catch {
      state.activeLoras = [];
    }
  } else {
    state.activeLoras = [];
  }
  syncLoraDraftFromActive();
  renderModelInfo();
  renderLoraCard();
}

async function applyLoras() {
  if (!state.currentModel || state.loading || state.loraBusy) return;
  const selected = [...state.loraDraft.entries()]
    .filter(([, v]) => v.checked)
    .map(([name, v]) => ({ name, scaling: Number(v.scaling) }));

  state.loraBusy = true;
  setLoraMessage(selected.length ? "Applying LoRAs…" : "Unloading LoRAs…");
  renderLoraCard();

  try {
    if (!selected.length) {
      await api("/v1/lora/unload", { method: "POST" });
      setLoraMessage("LoRAs unloaded.");
    } else {
      const res = await (await api("/v1/lora/load", { method: "POST", body: { loras: selected } })).json();
      const failed = res.failure || [];
      if (failed.length) {
        setLoraMessage(`Failed to load: ${failed.join(", ")}`, true);
      } else {
        setLoraMessage(`Applied ${(res.success || []).length} LoRA(s).`);
      }
    }
  } catch (e) {
    setLoraMessage(e.message, true);
  } finally {
    state.loraBusy = false;
    await refreshLoras();
    poll();
  }
}

async function unloadLoras() {
  if (!state.currentModel || state.loading || state.loraBusy) return;
  state.loraBusy = true;
  setLoraMessage("Unloading LoRAs…");
  renderLoraCard();
  try {
    await api("/v1/lora/unload", { method: "POST" });
    setLoraMessage("LoRAs unloaded.");
  } catch (e) {
    setLoraMessage(e.message, true);
  } finally {
    state.loraBusy = false;
    await refreshLoras();
    poll();
  }
}

function renderModelList() {
  const list = $("model-list");
  const filter = $("model-filter").value.trim().toLowerCase();
  const admin = state.permission === "admin";
  const byId = new Map(state.models.map((m) => [m.id, m]));
  const favorites = new Set(favoriteModels);

  // Favorites first (listed or not, so starred paths stay loadable), then
  // recently loaded paths the list doesn't have, then the rest of the list
  const models = [
    ...(admin ? favoriteModels.map((id) => byId.get(id) || { id, unlisted: true }) : []),
    ...(admin ? recentModels.filter((n) => !byId.has(n) && !favorites.has(n)).map((id) => ({ id, recent: true })) : []),
    ...state.models.filter((m) => !favorites.has(m.id)),
  ].filter((m) => !filter || m.id.toLowerCase().includes(filter));
  list.replaceChildren();

  for (const m of models) {
    const starred = favorites.has(m.id);
    const star = el(
      "button",
      {
        type: "button",
        class: "star" + (starred ? " starred" : ""),
        title: starred ? "Remove from favorites" : "Add to favorites",
        "aria-label": starred ? `Remove ${m.id} from favorites` : `Add ${m.id} to favorites`,
        "aria-pressed": starred ? "true" : "false",
      },
      icon("star"),
    );
    // The row selects on click and loads on double click; the star does neither
    star.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleFavorite(m.id);
    });
    star.addEventListener("dblclick", (e) => e.stopPropagation());

    list.append(
      el(
        "li",
        {
          role: "option",
          class: (m.id === state.selectedModel ? "selected " : "") + (isLoadedModel(m.id) ? "loaded" : ""),
          "aria-selected": m.id === state.selectedModel ? "true" : "false",
          title: m.meta?.n_ctx_train ? `${m.id} (trained context ${m.meta.n_ctx_train})` : m.id,
          onclick: () => {
            state.selectedModel = state.selectedModel === m.id ? null : m.id;
            renderModelList();
            syncOptions();
          },
          ondblclick: () => {
            state.selectedModel = m.id;
            renderModelList();
            syncOptions();
            loadModel();
          },
        },
        el("span", { class: "dot" }),
        el("span", { class: "model-name" }, m.id),
        m.recent ? el("span", { class: "tag" }, "recent") : null,
        m.unlisted ? el("span", { class: "tag", title: "Not in the model list, loads as a path" }, "path") : null,
        star,
      ),
    );
  }

  if (!models.length) {
    let text = "No models found";
    if (filter) text = "No match. Load takes the text above as a path under the model directory.";
    else if (!admin) text = "The admin key is needed to list models.";
    list.append(el("li", { class: "empty" }, text));
  }
}

async function refreshModels() {
  try {
    state.currentModel = await (await api("/v1/model")).json();
  } catch {
    state.currentModel = null;
  }

  // The model card only names the folder; /props has the full path
  state.modelPath = null;
  if (state.currentModel) {
    try {
      state.modelPath = trimPath((await (await api("/props")).json()).model_path || "") || null;
    } catch {
      // Fall back to matching on the folder name
    }
  }

  if (state.permission === "admin") {
    try {
      const data = await (await api("/v1/model/list")).json();
      state.models = (data.data || []).sort((a, b) => a.id.localeCompare(b.id));
    } catch (e) {
      state.models = [];
      setMessage(e.message, true);
    }
  }

  const candidates = [...favoriteModels, ...recentModels, ...state.models.map((m) => m.id)].map(trimPath);
  state.loadedName = candidates.filter(matchesLoadedPath).sort((a, b) => b.length - a.length)[0] || null;

  // With nothing picked, the form shows the loaded model's options
  if (!state.selectedModel && !$("model-filter").value.trim() && state.loadedName) {
    state.selectedModel = state.loadedName;
  }

  renderModelInfo();
  renderModelList();
  await refreshLoras();
  syncOptions();
}

// ---------------------------------------------------------------------------
// Load options

const SOURCE_KINDS = {
  default: { label: "default", title: "Not set: the backend default applies" },
  config: { label: "config.yml", title: "From use_as_default in config.yml" },
  model: { label: "tabby_config.yml", title: "From the model's tabby_config.yml" },
  edited: { label: "changed here", title: "Changed on this page" },
  cleared: { label: "cleared here", title: "Cleared on this page, so the backend default applies" },
};

const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

function editsFor(name) {
  if (!edits.has(name)) edits.set(name, { model: {}, draft_model: {} });
  return edits.get(name);
}

function inheritedOption(section, name) {
  const config = state.config;
  if (!config) return { value: null, source: null };
  const values = section === "model" ? config.settings : config.settings.draft_model || {};
  const sources = section === "model" ? config.sources : config.sources.draft_model || {};
  return { value: values[name] ?? null, source: typeof sources[name] === "string" ? sources[name] : null };
}

function optionState(section, name) {
  const inherited = inheritedOption(section, name);
  const changes = edits.get(state.configTarget)?.[section] || {};
  const edited = Object.hasOwn(changes, name);
  const value = edited ? changes[name] : inherited.value;

  let kind = "default";
  if (edited) kind = value === null ? "cleared" : "edited";
  else if (inherited.source === "tabby_config.yml") kind = "model";
  else if (inherited.source === "use_as_default") kind = "config";
  return { value, inherited, edited, kind };
}

function showValue(field, value) {
  if (value === null || value === undefined) return "auto";
  if (field.type === "bool") return value ? "on" : "off";
  if (Array.isArray(value)) return value.length ? value.join(", ") : "none";
  if (typeof value === "object") return Object.keys(value).length ? JSON.stringify(value) : "none";
  return String(value);
}

function sourceTitle(field, st) {
  const kind = SOURCE_KINDS[st.kind];
  if (!st.edited) return kind.title;
  const was = st.inherited.source
    ? `${showValue(field, st.inherited.value)} from ${st.inherited.source === "use_as_default" ? "config.yml" : st.inherited.source}`
    : `the default, ${showValue(field, field.default)}`;
  return `${kind.title} (was ${was})`;
}

function setOption(section, name, value) {
  const target = state.configTarget;
  if (!target) return;
  const changes = editsFor(target)[section];
  if (same(value, inheritedOption(section, name).value)) delete changes[name];
  else changes[name] = value;
  refreshOptionRow(section, name);
}

function undoOption(section, name) {
  const target = state.configTarget;
  if (!target) return;
  delete editsFor(target)[section][name];
  refreshOptionRow(section, name);
}

// Controls by field type. Each calls onSet with the parsed value, or null to
// leave the option unset; input it can't parse is marked and not applied.

function boolControl(field, st, onSet) {
  // The default's value is in the tooltip, so the label fits a narrow column
  const choices = [
    [null, "Default", `Backend default: ${showValue(field, field.default)}`],
    [true, "On"],
    [false, "Off"],
  ];
  return el(
    "div",
    { class: "segmented", role: "radiogroup", "aria-label": field.name },
    choices.map(([value, label, title]) =>
      el(
        "button",
        {
          type: "button",
          role: "radio",
          class: st.value === value ? "on" : "",
          "aria-checked": st.value === value ? "true" : "false",
          title,
          onclick: () => onSet(value),
        },
        label,
      ),
    ),
  );
}

function textInput(id, field, value, parse, onSet, attrs = {}) {
  const input = el("input", {
    type: "text",
    id,
    value: value ?? "",
    placeholder: `Default: ${showValue(field, field.default)}`,
    spellcheck: "false",
    autocomplete: "off",
    ...attrs,
  });
  input.addEventListener("change", () => {
    const raw = input.value.trim();
    if (!raw) return onSet(null);
    const parsed = parse(raw);
    input.classList.toggle("invalid", parsed === undefined);
    if (parsed !== undefined) onSet(parsed);
  });
  return input;
}

function numberOrUndefined(raw, integer) {
  const n = Number(raw);
  if (!Number.isFinite(n) || (integer && !Number.isInteger(n))) return undefined;
  return n;
}

function optionControl(field, section, st, onSet) {
  const id = `opt-${section}-${field.name}`;
  const value = st.value;

  switch (field.type) {
    case "bool":
      return boolControl(field, st, onSet);

    case "int":
    case "float": {
      const input = el("input", {
        type: "number",
        id,
        value: value ?? "",
        placeholder: `Default: ${showValue(field, field.default)}`,
        step: field.step ?? (field.type === "int" ? 1 : "any"),
        min: field.min ?? undefined,
        max: field.max ?? undefined,
      });
      input.addEventListener("change", () => {
        const raw = input.value.trim();
        if (!raw) return onSet(null);
        const n = numberOrUndefined(raw, field.type === "int");
        input.classList.toggle("invalid", n === undefined);
        if (n !== undefined) onSet(n);
      });
      return input;
    }

    case "choice": {
      if (field.free || field.name === "draft_model_name") {
        const listId = `${id}-choices`;
        const choices = field.name === "draft_model_name" ? state.draftModels : field.choices || [];
        return el(
          "div",
          { class: "free-choice" },
          textInput(id, field, value, (raw) => raw, onSet, { list: listId }),
          el("datalist", { id: listId }, choices.map((c) => el("option", { value: c }))),
        );
      }
      const choices = [...(field.choices || [])];
      if (value !== null && !choices.includes(String(value))) choices.push(String(value));
      const select = el(
        "select",
        { id },
        el("option", { value: "" }, `Default (${showValue(field, field.default)})`),
        choices.map((c) => el("option", { value: c }, c)),
      );
      select.value = value ?? "";
      select.addEventListener("change", () => onSet(select.value || null));
      return select;
    }

    case "list":
      return textInput(
        id,
        field,
        Array.isArray(value) ? value.join(", ") : value,
        (raw) => {
          const items = raw.split(/[\s,]+/).filter(Boolean).map((item) => numberOrUndefined(item, false));
          return items.includes(undefined) ? undefined : items;
        },
        onSet,
      );

    case "number_or_auto":
      return textInput(id, field, value, (raw) => (raw.toLowerCase() === "auto" ? "auto" : numberOrUndefined(raw, false)), onSet);

    case "json": {
      const area = el("textarea", {
        id,
        rows: value && Object.keys(value).length > 1 ? 4 : 2,
        spellcheck: "false",
        placeholder: `Default: ${showValue(field, field.default)}. A JSON object, e.g. {"key": "value"}`,
      });
      area.value = value === null || value === undefined ? "" : JSON.stringify(value, null, 2);
      area.addEventListener("change", () => {
        const raw = area.value.trim();
        if (!raw) return onSet(null);
        let parsed;
        try {
          parsed = JSON.parse(raw);
        } catch {
          parsed = undefined;
        }
        const valid = parsed !== null && typeof parsed === "object" && !Array.isArray(parsed);
        area.classList.toggle("invalid", !valid);
        if (valid) onSet(parsed);
      });
      return area;
    }

    case "text":
      // layer_map: a JSON list of layer indices, or a string
      return textInput(
        id,
        field,
        value === null || typeof value === "string" ? value : JSON.stringify(value),
        (raw) => {
          if (!raw.startsWith("[")) return raw;
          try {
            return JSON.parse(raw);
          } catch {
            return undefined;
          }
        },
        onSet,
      );

    default:
      return textInput(id, field, value, (raw) => raw, onSet);
  }
}

function optionRow(section, field) {
  const st = optionState(section, field.name);
  const kind = SOURCE_KINDS[st.kind];
  const row = el(
    "div",
    { class: `opt opt-${st.kind}`, "data-key": `${section}.${field.name}` },
    el(
      "div",
      { class: "opt-head" },
      // Hovering shows the full name and the description (showOptionTip)
      el("label", { for: `opt-${section}-${field.name}`, "data-tip": `${section}.${field.name}` }, field.name),
      el("span", { class: `src src-${st.kind}`, title: sourceTitle(field, st) }, kind.label),
      el(
        "button",
        {
          type: "button",
          class: "opt-undo",
          hidden: !st.edited,
          title: "Undo this change",
          "aria-label": `Undo the change to ${field.name}`,
          onclick: () => undoOption(section, field.name),
        },
        icon("undo"),
      ),
    ),
    optionControl(field, section, st, (value) => setOption(section, field.name, value)),
    view.descriptions && field.description ? el("p", { class: "opt-desc" }, field.description) : null,
  );
  row.hidden = view.onlySet && st.kind === "default";
  return row;
}

function fieldByKey(key) {
  const [section, name] = key.split(".");
  for (const group of state.schema?.groups || []) {
    if (group.section !== section) continue;
    const field = group.fields.find((f) => f.name === name);
    if (field) return { group, field };
  }
  return null;
}

function refreshOptionRow(section, name) {
  const key = `${section}.${name}`;
  const found = fieldByKey(key);
  const old = $("options-form").querySelector(`[data-key="${CSS.escape(key)}"]`);
  if (found && old) old.replaceWith(optionRow(section, found.field));
  renderGroupCounts();
  renderLegend();
  updateModelButtons();
}

function groupCounts(group) {
  let set = 0;
  let changed = 0;
  for (const field of group.fields) {
    const st = optionState(group.section, field.name);
    if (st.kind !== "default") set++;
    if (st.edited) changed++;
  }
  return { set, changed };
}

function renderGroupCounts() {
  for (const details of $("options-form").querySelectorAll("details.opt-group")) {
    const group = state.schema.groups.find((g) => g.name === details.dataset.group);
    const { set, changed } = groupCounts(group);
    details.querySelector(".count").textContent = set ? `${set} set` + (changed ? `, ${changed} changed` : "") : "";
  }
}

function renderLegend() {
  const counts = { default: 0, config: 0, model: 0, edited: 0, cleared: 0 };
  if (state.schema && state.configTarget) {
    for (const group of state.schema.groups) {
      for (const field of group.fields) counts[optionState(group.section, field.name).kind]++;
    }
  }
  const legend = $("options-legend");
  legend.hidden = !state.configTarget;
  legend.replaceChildren(
    ...["model", "config", "edited", "cleared", "default"]
      .filter((kind) => counts[kind] || kind !== "cleared")
      .map((kind) =>
        el("span", { class: `src src-${kind}`, title: SOURCE_KINDS[kind].title }, `${SOURCE_KINDS[kind].label} · ${counts[kind]}`),
      ),
  );
  $("reset-edits").hidden = !(counts.edited + counts.cleared);
}

function renderOptions() {
  const form = $("options-form");
  const note = $("options-note");
  const target = listTarget();
  $("options-target").textContent = target ? `for ${target}` : "";
  note.classList.remove("error");

  if (!state.schema || !target || state.configTarget !== target) {
    form.replaceChildren();
    if (state.permission !== "admin") note.textContent = "The admin key is needed to load models.";
    else if (!target) note.textContent = "Pick a model to see the options it loads with.";
    else note.textContent = state.configError || (state.schema ? "Reading the model's options…" : "");
    note.classList.toggle("error", !!state.configError);
    renderLegend();
    updateModelButtons();
    return;
  }

  const config = state.config;
  const notes = [];
  if (!config) {
    notes.push("Not a model folder in the model directory. Options set here apply to a load of this path.");
  } else if (config.has_tabby_config) {
    notes.push("The model's tabby_config.yml and config.yml's use_as_default fill in these options. Anything else gets the backend default.");
  } else {
    notes.push("This model has no tabby_config.yml: config.yml's use_as_default fills in options, and anything else gets the backend default.");
  }
  if (config?.ignored?.length) {
    notes.push(`tabby_config.yml also sets ${config.ignored.join(", ")}, which a load request can't set; those still apply.`);
  }
  note.textContent = notes.join(" ");

  form.replaceChildren(
    ...state.schema.groups.map((group) => {
      const { set } = groupCounts(group);
      const open = view.openGroups[group.name] ?? (set > 0 || group === state.schema.groups[0]);
      const details = el(
        "details",
        { class: "opt-group", "data-group": group.name, open },
        el("summary", {}, group.name, el("span", { class: "count" })),
        el("div", { class: "opt-grid" }, group.fields.map((field) => optionRow(group.section, field))),
      );
      details.addEventListener("toggle", () => {
        view.openGroups[group.name] = details.open;
        save("status-view", view);
      });
      return details;
    }),
  );
  renderGroupCounts();
  renderLegend();
  updateModelButtons();
}

// Fetch the options that apply to the list target, keeping changes made for
// other models in case they're picked again
let optionsTimer = null;
let optionsRequest = 0;

function syncOptions(force = false) {
  const name = listTarget();
  if (name === state.configTarget && !force) {
    renderOptions();
    return;
  }

  clearTimeout(optionsTimer);
  const request = ++optionsRequest;
  state.configError = null;
  if (state.configTarget !== name) {
    state.config = null;
    state.configTarget = null;
  }
  renderOptions();
  if (!name || state.permission !== "admin") return;

  // Typed paths are looked up once typing pauses
  const delay = name === state.selectedModel ? 0 : 350;
  optionsTimer = setTimeout(async () => {
    let config = null;
    try {
      config = await (await api(`/v1/model/load_config?model_name=${encodeURIComponent(name)}`)).json();
    } catch (e) {
      if (request !== optionsRequest) return;
      // A path that doesn't exist (yet) can still be edited and tried
      if (e.status !== 404) {
        state.configError = e.message;
        renderOptions();
        return;
      }
    }
    if (request !== optionsRequest) return;
    state.config = config;
    state.configTarget = name;
    renderOptions();
  }, delay);
}

// The options a load of the target gets: everything set, inherited or changed
function effectiveOptions() {
  // Options the form doesn't show (backend) keep the value the model inherits,
  // so a load or a save doesn't drop them
  const { draft_model: inheritedDraft, ...inherited } = state.config?.settings || {};
  const options = { ...inherited };
  const draft = { ...inheritedDraft };
  for (const group of state.schema?.groups || []) {
    const target = group.section === "model" ? options : draft;
    for (const field of group.fields) {
      const { value } = optionState(group.section, field.name);
      if (value === null || value === undefined) delete target[field.name];
      else target[field.name] = value;
    }
  }
  if (Object.keys(draft).length) options.draft_model = draft;
  return options;
}

function updateModelButtons() {
  const admin = state.permission === "admin";
  const name = listTarget();
  const ready = !!name && state.configTarget === name;
  const loadButton = $("load-model");
  loadButton.textContent = name && isLoadedModel(name) ? "Reload" : "Load";
  loadButton.disabled = !admin || !!state.loading || !ready;
  $("save-options").disabled = !admin || !ready || !state.config;

  const copied = load(COPIED_OPTIONS_KEY, null);
  $("copy-options").disabled = !ready;
  $("paste-options").disabled = !ready || !copied;
  $("paste-options").title = copied
    ? `Set these options to the ones copied from ${copied.model}`
    : "Copy a model's options first";
}

// ---- Copy and paste between models

// Kept in local storage, so a copy survives a reload and reaches other tabs
const COPIED_OPTIONS_KEY = "copied-load-options";

// Copy the options the form shows: what a load of this model would use
function copyOptions() {
  const name = state.configTarget;
  if (!name) return;
  save(COPIED_OPTIONS_KEY, { model: name, options: effectiveOptions() });
  setMessage(`Copied the load options of ${name}. Pick another model and paste them there.`);
  updateModelButtons();
}

// Make the form match the copied options: each option the copy sets gets its
// value, and the rest are cleared to the backend default. These are changes
// like any other, undone the same way, and nothing is loaded or saved
function pasteOptions() {
  const copied = load(COPIED_OPTIONS_KEY, null);
  const name = state.configTarget;
  if (!copied || !name || !state.schema) return;

  const changes = editsFor(name);
  for (const group of state.schema.groups) {
    const source = group.section === "model" ? copied.options : copied.options.draft_model || {};
    for (const field of group.fields) {
      const value = source[field.name] ?? null;
      if (same(value, inheritedOption(group.section, field.name).value)) delete changes[group.section][field.name];
      else changes[group.section][field.name] = value;
    }
  }
  renderOptions();
  setMessage(`Pasted the load options of ${copied.model}. Load, or save them to tabby_config.yml, to apply them.`);
}

async function loadModel() {
  const name = listTarget();
  if (!name || state.loading || state.configTarget !== name) return;

  const bar = $("load-progress");
  setMessage("");
  state.loading = name;
  bar.hidden = false;
  bar.firstElementChild.style.width = "0";
  renderModelInfo();
  updateModelButtons();

  try {
    // Loading the model that is already loaded is a no-op, so a reload with
    // different options needs an unload first
    if (isLoadedModel(name)) {
      setMessage("Unloading…");
      await api("/v1/model/unload", { method: "POST" });
      announceModelChange();
    }

    // The form shows every option that applies to the model, so it loads as
    // the complete set: an option cleared here gets the backend default
    // instead of coming back from tabby_config.yml or use_as_default
    const body = { inherit_defaults: false, ...effectiveOptions(), model_name: name };
    const res = await api("/v1/model/load", { method: "POST", body });
    for await (const data of sseData(res)) {
      const event = JSON.parse(data);
      if (event.error) throw new Error(event.error.message);
      // Warmup runs once the weights are loaded and counts steps, not modules
      const warmup = event.model_type === "warmup";
      if (warmup !== state.warmingUp) {
        state.warmingUp = warmup;
        renderModelInfo();
      }
      if (warmup) {
        setMessage(`Warming up: step ${event.module} / ${event.modules}`);
      } else {
        const label = event.model_type === "model" ? "model" : `${event.model_type} model`;
        setMessage(`Loading ${label}: ${event.module} / ${event.modules} modules`);
      }
      bar.firstElementChild.style.width = `${(100 * event.module) / event.modules}%`;
    }
    setMessage(`Loaded ${name}`);
    rememberModel(name);
  } catch (e) {
    setMessage(e.message, true);
  } finally {
    state.loading = false;
    state.warmingUp = false;
    bar.hidden = true;
    announceModelChange();
    await refreshModels();
  }
}

async function unloadModel() {
  if (!state.currentModel || state.loading) return;
  if (state.status?.jobs.length && !confirm("Unloading the model ends the requests in progress. Unload anyway?")) return;
  try {
    await api("/v1/model/unload", { method: "POST" });
    setMessage("Model unloaded");
  } catch (e) {
    setMessage(e.message, true);
  }
  announceModelChange();
  await refreshModels();
}

// Save the options as the target model's tabby_config.yml. The server leaves
// out whatever only repeats config.yml's use_as_default
async function saveOptions() {
  const name = listTarget();
  if (!name || state.configTarget !== name) return;
  const question =
    `Save these load options to the tabby_config.yml of ${name}?\n\n` +
    "Options that only repeat config.yml's use_as_default are left out, unless the file already has them. " +
    "An existing file is kept as tabby_config.bak.";
  if (!confirm(question)) return;

  const button = $("save-options");
  button.disabled = true;
  try {
    const res = await api("/v1/model/load_config/save", {
      method: "POST",
      body: { model_name: name, settings: effectiveOptions() },
    });
    const data = await res.json();
    const { draft_model: draft = {}, ...rest } = data.saved;
    const count = Object.keys(rest).length + Object.keys(draft).length;
    const backup = data.backup ? ` The previous file is kept as ${data.backup}.` : "";
    if (data.removed) {
      setMessage(`Removed the tabby_config.yml of ${name}, since every option matches use_as_default.${backup}`);
    } else if (!count) {
      setMessage("Nothing to save: every option matches use_as_default.");
    } else {
      setMessage(`Saved ${count} option${count === 1 ? "" : "s"} to the tabby_config.yml of ${name}.${backup}`);
    }

    // Show what applies to the model now
    edits.delete(name);
    syncOptions(true);
  } catch (e) {
    setMessage(e.message, true);
  } finally {
    updateModelButtons();
  }
}

async function loadSchema() {
  try {
    state.schema = await (await api("/v1/model/load_options")).json();
  } catch (e) {
    state.schema = null;
    state.configError = `Could not read the load options: ${e.message}`;
  }
  try {
    state.draftModels = ((await (await api("/v1/model/draft/list")).json()).data || []).map((m) => m.id).sort();
  } catch {
    state.draftModels = [];
  }
}

// ---------------------------------------------------------------------------
// Live status

const RUNNING_STAGES = new Set(["prefill", "generating", "resuming"]);

const STAGE_LABELS = {
  queued: "queued",
  prefill: "prefill",
  generating: "generating",
  waiting: "waiting",
  resuming: "resuming",
  finished: "finished",
};

let pollTimer = null;
let polling = false;

function setPollState(ok, message = "") {
  const pill = $("poll-state");
  pill.textContent = ok ? "live" : "paused";
  pill.className = "pill " + (ok ? "ok" : "bad");
  pill.title = ok ? `Updated every ${POLL_INTERVAL / 1000} s` : message || "Not connected";
}

async function poll() {
  // Overlapping polls would add samples a moment apart, which makes the rates jump
  if (polling) return;
  polling = true;
  clearTimeout(pollTimer);
  if (state.permission) {
    try {
      const data = await (await api("/v1/status")).json();
      const t = performance.now() / 1000;
      const last = state.lastCounters;
      const isPrefilling = (data.jobs || []).some(j => j.stage === "prefill" || j.stage === "resuming");
      if (last && t > last.t) {
        const dt = t - last.t;
        const dPrefill = Math.max(data.prefilled_tokens - last.prefilled, 0);
        let prefillRate = dPrefill / dt;
        // Prefill reports in whole chunks (e.g. +4096 every ~3s), which otherwise plots
        // as 8,000+ T/s spikes surrounded by zeros. Spread each chunk's delta evenly across
        // the polling slots elapsed since prefill started / last chunk landed.
        if (dPrefill > 0 && state.prefillSpanStart != null && t > state.prefillSpanStart) {
          const spanDt = t - state.prefillSpanStart;
          if (spanDt > dt * 1.2 && spanDt <= 30) {
            prefillRate = dPrefill / spanDt;
            for (let i = state.history.length - 1; i >= 0; i--) {
              if (state.history[i].t <= state.prefillSpanStart) break;
              if (state.history[i].prefill === 0) state.history[i].prefill = prefillRate;
            }
          }
          state.prefillSpanStart = isPrefilling ? t : null;
        } else if (dPrefill === 0) {
          if (isPrefilling) {
            if (state.prefillSpanStart == null) state.prefillSpanStart = last.t;
          } else {
            state.prefillSpanStart = null;
          }
        }
        state.history.push({
          t,
          gen: Math.max(data.generated_tokens - last.generated, 0) / dt,
          prefill: prefillRate,
        });
        while (state.history.length && t - state.history[0].t > HISTORY_SECONDS) state.history.shift();
      }
      state.lastCounters = { t, generated: data.generated_tokens, prefilled: data.prefilled_tokens };

      // A model loaded, swapped or unloaded elsewhere (an inline load, another client).
      // The models list and load options aren't touched by that; the loaded model is
      if (state.statusModel !== undefined && data.model !== state.statusModel && !state.loading) refreshModels();
      state.statusModel = data.model;

      const prevStatusLoras = state.statusLoras;
      const loraSig = JSON.stringify(data.loras || []);
      const lorasChanged = prevStatusLoras !== null && loraSig !== prevStatusLoras;
      state.statusLoras = loraSig;
      state.status = data;
      if (lorasChanged) {
        state.activeLoras = data.loras || [];
        syncLoraDraftFromActive();
        renderModelInfo();
        renderLoraCard();
      } else if (prevStatusLoras === null && state.currentModel) {
        renderModelInfo();
      }
      setPollState(true);
      // A server that stopped keeping request text (restarted with the option off)
      if (state.inspect && data.job_text === false) closeInspector();
      renderLive();
      if (state.usageExpanded) fetchUsage();
      fetchUsageCollapsed();
      if (state.inspect) await pollInspect();
    } catch (e) {
      setPollState(false, e.message);
    }
  } else {
    setPollState(false, "Not connected");
  }
  polling = false;
  pollTimer = setTimeout(poll, document.hidden ? HIDDEN_POLL_INTERVAL : POLL_INTERVAL);
}

// The rate over the last few samples, which smooths out the poll jitter
function recentRate(key, samples = Math.round((RATE_WINDOW_SECONDS * 1000) / POLL_INTERVAL)) {
  const tail = state.history.slice(-samples);
  return tail.length ? tail.reduce((sum, s) => sum + s[key], 0) / tail.length : null;
}

function renderTiles() {
  const data = state.status;
  const jobs = data?.jobs || [];
  const count = (pred) => jobs.filter(pred).length;
  const tiles = [
    ["Running", count((j) => RUNNING_STAGES.has(j.stage)), "Requests being processed"],
    ["Waiting", count((j) => j.stage === "waiting"), "Requeued requests waiting for room in the cache"],
    ["Queued", count((j) => j.stage === "queued"), "Requests not started yet"],
    ["Output", `${fmtRate(recentRate("gen"))} T/s`, "Tokens generated per second, all requests"],
    ["Prompt", `${fmtRate(recentRate("prefill"))} T/s`, "Prompt tokens processed per second, cached ones not counted"],
    ["Completed", fmtCount(data?.completed ?? 0), "Requests finished since the server started"],
    ["Generated", fmtCount(data?.generated_tokens ?? 0), "Tokens generated since the server started"],
  ];
  $("tiles").replaceChildren(
    ...tiles.map(([label, value, title]) =>
      el("div", { class: "tile", title }, el("div", { class: "tile-value" }, String(value)), el("div", { class: "tile-label" }, label)),
    ),
  );
}

function cssVar(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function drawChart(canvas, key, color) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const now = performance.now() / 1000;
  const points = state.history.map((s) => [s.t, s[key]]);
  const peak = Math.max(1, ...points.map(([, v]) => v));
  // A round top for the scale
  const magnitude = 10 ** Math.floor(Math.log10(peak));
  const top = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((m) => m >= peak);

  const pad = { left: 44, right: 6, top: 6, bottom: 4 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const x = (t) => pad.left + plotW * (1 - (now - t) / HISTORY_SECONDS);
  const y = (v) => pad.top + plotH * (1 - v / top);

  ctx.font = `10px ${cssVar("--sans", "sans-serif")}`;
  ctx.fillStyle = cssVar("--fg-muted", "#888");
  ctx.strokeStyle = cssVar("--border", "rgba(0,0,0,0.1)");
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const fraction of [0, 0.5, 1]) {
    const v = top * fraction;
    ctx.beginPath();
    ctx.moveTo(pad.left, Math.round(y(v)) + 0.5);
    ctx.lineTo(width - pad.right, Math.round(y(v)) + 0.5);
    ctx.stroke();
    ctx.fillText(fmtRate(v), pad.left - 6, y(v));
  }

  if (points.length < 2) return;
  ctx.beginPath();
  points.forEach(([t, v], i) => (i ? ctx.lineTo(x(t), y(v)) : ctx.moveTo(x(t), y(v))));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  ctx.stroke();

  ctx.lineTo(x(points.at(-1)[0]), y(0));
  ctx.lineTo(x(points[0][0]), y(0));
  ctx.closePath();
  ctx.globalAlpha = 0.15;
  ctx.fillStyle = color;
  ctx.fill();
  ctx.globalAlpha = 1;
}

function renderCharts() {
  drawChart($("chart-gen"), "gen", cssVar("--chart-gen", "#c2410c"));
  drawChart($("chart-prefill"), "prefill", cssVar("--chart-prefill", "#2563eb"));
  $("chart-gen-now").textContent = `${fmtRate(recentRate("gen"))} T/s`;
  $("chart-prefill-now").textContent = `${fmtRate(recentRate("prefill"))} T/s`;
}

// A bar with segments [{value, class, title}] out of total
function meter(segments, total) {
  return el(
    "div",
    { class: "meter" },
    segments.map((s) =>
      el("div", { class: `meter-seg ${s.class}`, style: `width:${total ? (100 * s.value) / total : 0}%`, title: s.title }),
    ),
  );
}

function renderCache() {
  const cache = state.status?.cache;
  const box = $("cache-stats");
  if (!cache) {
    box.replaceChildren(el("p", { class: "muted" }, "No model loaded"));
    return;
  }

  const max = cache.max_tokens;
  const used = cache.used_tokens;
  const free = cache.free_tokens;
  const held = Math.max(max - used - free, 0);
  const rows = [
    el(
      "div",
      { class: "cache-row" },
      el("div", { class: "cache-head" }, el("strong", {}, "VRAM"), el("span", { class: "muted" }, `${fmtCount(max)} tokens`)),
      meter(
        [
          { value: used, class: "seg-used", title: `${used.toLocaleString()} tokens in pages active requests use` },
          { value: held, class: "seg-held", title: `${held.toLocaleString()} tokens of cached prompts no request uses right now` },
        ],
        max,
      ),
      el(
        "div",
        { class: "cache-detail" },
        el("span", {}, el("i", { class: "key seg-used" }), `in use ${fmtCount(used)} (${pct(used, max)})`),
        el("span", {}, el("i", { class: "key seg-held" }), `idle cached ${fmtCount(held)}`),
        el("span", {}, `empty ${fmtCount(free)}`),
        el("span", { title: "Tokens of complete prompt pages a later request could reuse, in use or not" }, `reusable ${fmtCount(cache.cached_tokens)}`),
      ),
    ),
  ];

  if (cache.tier_max_tokens) {
    const tier = cache.tier_cached_tokens;
    rows.push(
      el(
        "div",
        { class: "cache-row" },
        el("div", { class: "cache-head" }, el("strong", {}, "System memory"), el("span", { class: "muted" }, `${fmtCount(cache.tier_max_tokens)} tokens`)),
        meter([{ value: tier, class: "seg-tier", title: `${tier.toLocaleString()} reusable tokens held only in system memory` }], cache.tier_max_tokens),
        el("div", { class: "cache-detail" }, el("span", {}, `${fmtCount(tier)} more reusable tokens (${pct(tier, cache.tier_max_tokens)})`)),
      ),
    );
  }

  if (cache.disk_max_bytes) {
    rows.push(
      el(
        "div",
        { class: "cache-row" },
        el("div", { class: "cache-head" }, el("strong", {}, "Disk"), el("span", { class: "muted" }, `${fmtBytes(cache.disk_max_bytes)} for all models`)),
        meter(
          [{ value: cache.disk_used_bytes, class: "seg-disk", title: `${fmtBytes(cache.disk_used_bytes)} written for this model` }],
          cache.disk_max_bytes,
        ),
        el(
          "div",
          { class: "cache-detail" },
          el("span", {}, `${fmtBytes(cache.disk_used_bytes)} for this model`),
          el("span", {}, `${fmtCount(cache.disk_cached_tokens)} more reusable tokens`),
          el("span", {}, `${cache.disk_pages.toLocaleString()} pages, ${cache.disk_states.toLocaleString()} checkpoints`),
        ),
      ),
    );
  }

  if (cache.hit_rate !== null && cache.hit_rate !== undefined) {
    const sources = [];
    const tierRate = cache.tier_max_tokens ? cache.tier_hit_rate : null;
    const diskRate = cache.disk_max_bytes ? cache.disk_hit_rate : null;
    const vram = cache.hit_rate - (tierRate || 0);
    sources.push(`${Math.round(vram * 100)}% from VRAM`);
    if (tierRate !== null) sources.push(`${Math.round(Math.max(tierRate - (diskRate || 0), 0) * 100)}% from system memory`);
    if (diskRate !== null) sources.push(`${Math.round(diskRate * 100)}% from disk`);
    rows.push(
      el(
        "div",
        { class: "cache-row hit-rate", title: "The part of prompt pages served from the cache instead of being processed, since the model loaded" },
        el("strong", {}, `Hit rate ${Math.round(cache.hit_rate * 100)}%`),
        el("span", { class: "muted" }, sources.join(" · ")),
      ),
    );
  }
  box.replaceChildren(...rows);
}

// ---------------------------------------------------------------------------
// Persistent usage statistics

function usageTokens(n) {
  // Short form with the exact value on hover
  return el("span", { title: n.toLocaleString() }, fmtCount(n));
}

function usageStat(label, value, title) {
  return el("div", { class: "usage-stat", title: title || "" },
    el("div", { class: "usage-stat-value" }, value),
    el("div", { class: "usage-stat-label" }, label));
}

function usageViewParams() {
  const view = state.usageView;
  const params = new URLSearchParams();
  if (view.kind === "custom" || view.kind === "drill") {
    params.set("period", "custom");
    params.set("start", String(Math.floor(view.start / 1000)));
    params.set("end", String(Math.floor(view.end / 1000)));
    if (view.granularity) params.set("granularity", view.granularity);
  } else {
    params.set("period", view.period);
    if (view.granularity) params.set("granularity", view.granularity);
  }
  if (state.usageModel) params.set("model", state.usageModel);
  return params;
}

function usageBaseView() {
  // Preserve the selected metric across period/model resets
  const metric = state.usageView?.metric || $("usage-metric")?.value || "tokens";
  if (state.usageCustom) {
    return {
      kind: "custom",
      start: new Date(state.usageCustom.start).getTime(),
      end: new Date(state.usageCustom.end).getTime(),
      granularity: granularityForSpan(new Date(state.usageCustom.end) - new Date(state.usageCustom.start)),
      metric,
      hidden: new Set(),
      back: [],
    };
  }
  // Ask for an explicit granularity so the client and the server always
  // agree, even on server versions that pick their own default
  const periodGranularity = {
    today: "hour",
    week: "day",
    month: "day",
    year: "week",
    since_server_start: "hour",
    since_model_load: "hour",
  }[state.usagePeriod];
  return { kind: "period", period: state.usagePeriod, granularity: periodGranularity ?? null, metric, hidden: new Set(), back: [] };
}

async function fetchUsage(force = false) {
  const now = performance.now();
  if (!force && now - state.usageFetchedAt < 5000) return;
  state.usageFetchedAt = now;
  if (!state.permission || !state.usageExpanded) return;
  if (!state.usageView) state.usageView = usageBaseView();
  try {
    const response = await api(`/v1/usage-stats?${usageViewParams()}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.usage = await response.json();
    renderUsage();
  } catch (e) {
    // Show a clear message instead of an empty card, and retry on the next poll
    const box = $("usage-totals");
    if (box && !state.usage) {
      box.replaceChildren(el("span", { class: "muted" },
        "Usage statistics are unavailable (the server may be an older version or recording is disabled)."));
    }
  }
}

function usageResetView() {
  state.usageView = usageBaseView();
  state.usageFetchedAt = 0;
  fetchUsage(true);
}

function setUsageModelsExpanded(expanded) {
  state.usageModelsExpanded = expanded;
  save("usage-models-expanded", expanded);
  $("usage-models-body").hidden = !expanded;
  $("usage-models-toggle").setAttribute("aria-expanded", String(expanded));
}

function setUsageExpanded(expanded) {
  state.usageExpanded = expanded;
  save("usage-expanded", expanded);
  $("usage-body").hidden = !expanded;
  $("usage-toggle").setAttribute("aria-expanded", String(expanded));
  if (expanded) {
    state.usageFetchedAt = 0;
    fetchUsage(true);
  } else {
    state.usageTodayFetchedAt = -Infinity;
    fetchUsageCollapsed();
  }
}

async function fetchUsageCollapsed() {
  const now = performance.now();
  if (now - state.usageTodayFetchedAt < 30000) return;
  state.usageTodayFetchedAt = now;
  if (!state.permission) return;
  try {
    const params = new URLSearchParams({ period: "today" });
    if (state.usageModel) params.set("model", state.usageModel);
    const data = await (await api(`/v1/usage-stats?${params}`)).json();
    if (!data.totals?.enabled) {
      $("usage-today").textContent = "disabled in config.yml";
      return;
    }
    $("usage-today").textContent = `today: ${fmtCount(data.totals.total_tokens)} tokens`;
  } catch (e) {
    // Keep the last summary; the poll loop retries
  }
}

function renderUsage() {
  const box = $("usage-totals");
  const modelsBox = $("usage-models");
  const note = $("usage-note");
  const data = state.usage;
  if (!data) {
    box.replaceChildren(el("span", { class: "muted" }, "Loading…"));
    return;
  }
  const t = data.totals;
  if (!t) {
    box.replaceChildren(el("span", { class: "muted" },
      "Usage statistics are unavailable from this server version. Update TabbyAPI to see them."));
    return;
  }
  if (!t.enabled) {
    box.replaceChildren(el("span", { class: "muted" },
      "Enable statistics.enabled in config.yml to record persistent usage statistics."));
    modelsBox.replaceChildren();
    note.textContent = "";
    return;
  }
  const hit = t.hit_rate === null || t.hit_rate === undefined ? "–" : `${Math.round(t.hit_rate * 100)}%`;
  box.replaceChildren(
    usageStat("Completed", fmtCount(t.requests), `${t.requests.toLocaleString()} completed requests`),
    usageStat("Failed", fmtCount(t.failed), `${t.failed.toLocaleString()} failed requests`),
    usageStat("Aborted", fmtCount(t.aborted), `${t.aborted.toLocaleString()} aborted requests`),
    usageStat("Input", usageTokens(t.input_tokens), `${t.input_tokens.toLocaleString()} input tokens`),
    usageStat("Cached (VRAM)", usageTokens(t.cached_vram), `${t.cached_vram.toLocaleString()} cached input tokens from VRAM`),
    usageStat("Cached (RAM)", usageTokens(t.cached_ram), `${t.cached_ram.toLocaleString()} cached input tokens from system memory`),
    usageStat("Cached (disk)", usageTokens(t.cached_disk), `${t.cached_disk.toLocaleString()} cached input tokens from disk`),
    usageStat("Cached total", usageTokens(t.cached_total), `${t.cached_total.toLocaleString()} cached input tokens`),
    usageStat("Uncached", usageTokens(t.uncached), `${t.uncached.toLocaleString()} input tokens processed`),
    usageStat("Recomputed", usageTokens(t.recomputed_prefill || 0), `${(t.recomputed_prefill || 0).toLocaleString()} prefill tokens recomputed by requeue rounds after eviction`),
    usageStat("Output", usageTokens(t.output_tokens), `${t.output_tokens.toLocaleString()} output tokens`),
    usageStat("Total", usageTokens(t.total_tokens), `${t.total_tokens.toLocaleString()} input + output tokens`),
    usageStat("Cache hit rate", hit, "Cached input over all input, from cumulative counts"),
    usageStat("Prefill", t.prefill_tps === null ? "–" : `${fmtRate(t.prefill_tps)} T/s`, "Uncached input per second, cumulative"),
    usageStat("Generation", t.gen_tps === null ? "–" : `${fmtRate(t.gen_tps)} T/s`, "Output tokens per second, cumulative"),
  );
  const costs = [];
  if (t.electricity_cost !== null && t.electricity_cost !== undefined) {
    costs.push(`Estimated electricity: ${t.electricity_cost.toFixed(2)} (est. ${t.electricity_kwh.toFixed(3)} kWh busy time)`);
  }
  if (t.api_cost !== null && t.api_cost !== undefined) {
    costs.push(`Hypothetical API cost: ${t.api_cost.toFixed(2)} at the configured prices`);
  }
  note.textContent = costs.length ? costs.join(" · ") + " — estimates only." : "";
  // Hide cost metric options until the matching prices are configured
  const cs = usageCostSettings(data);
  const electricityConfigured = cs.power_watts != null && cs.electricity_price_per_kwh != null;
  const apiConfigured = cs.api_price_input_per_million != null
    && cs.api_price_cached_per_million != null && cs.api_price_output_per_million != null;
  const metricSelect = $("usage-metric");
  for (const option of metricSelect.options) {
    if (option.value === "electricity") option.hidden = !electricityConfigured;
    if (option.value === "api_cost") option.hidden = !apiConfigured;
  }
  if ((metricSelect.value === "electricity" && !electricityConfigured)
    || (metricSelect.value === "api_cost" && !apiConfigured)) {
    metricSelect.value = "tokens";
    if (state.usageView) state.usageView.metric = "tokens";
  }
  renderUsageChart(data);
  const modelRows = (data.models || []).map((m) =>
    el("div", { class: "usage-model-row" },
      el("span", { class: "usage-model-name" }, m.model),
      el("span", {}, `${m.loads.toLocaleString()} loads`),
      el("span", {}, `loaded ${fmtDuration(m.loaded_seconds)}`),
      el("span", {}, `inference ${fmtDuration(m.inference_seconds)}`),
      el("span", {}, `busy ${fmtDuration(m.busy_seconds ?? 0)}`),
      el("span", {}, `${fmtCount(m.input_tokens)} in / ${fmtCount(m.output_tokens)} out`),
      el("span", {}, m.prefill_tps === null ? "–" : `${fmtRate(m.prefill_tps)} T/s prefill`),
      el("span", {}, m.gen_tps === null ? "–" : `${fmtRate(m.gen_tps)} T/s gen`),
    ));
  modelsBox.replaceChildren(
    ...(modelRows.length ? modelRows : [
      el("span", { class: "muted" }, "No model activity in the selected period."),
    ]),
  );
  // The breakdown header always shows how many models the current
  // period and filter produced, even while collapsed
  $("usage-models-count").textContent = modelRows.length
    ? `${modelRows.length.toLocaleString()} model${modelRows.length === 1 ? "" : "s"}`
    : "";
  // Keep the model filter in sync with what the server knows about
  const select = $("usage-model");
  const wanted = new Set(["", ...(data.models || []).map((m) => m.model)]);
  if (state.usageModel) wanted.add(state.usageModel);
  if (select.options.length !== wanted.size || [...select.options].some((o) => !wanted.has(o.value))) {
    select.replaceChildren(
      el("option", { value: "" }, "All models"),
      ...[...wanted].filter((v) => v).map((v) => el("option", { value: v }, v)),
    );
    select.value = state.usageModel;
  }
}

const USAGE_SERIES = [
  { key: "cached_vram", label: "Cached VRAM", color: "#2563eb" },
  { key: "cached_ram", label: "Cached RAM", color: "#7c3aed" },
  { key: "cached_disk", label: "Cached SSD", color: "#9ca3af" },
  { key: "uncached", label: "Uncached input", color: "#ea580c" },
  { key: "output_tokens", label: "Output", color: "#16a34a" },
];

function usageCostSettings(data) {
  const cs = data.cost_settings || {};
  const override = state.usageModel ? cs.api_prices?.[state.usageModel] : null;
  return {
    power_watts: cs.power_watts,
    electricity_price_per_kwh: cs.electricity_price_per_kwh,
    api_price_input_per_million: override?.input_per_million ?? cs.api_price_input_per_million,
    api_price_cached_per_million: override?.cached_per_million ?? cs.api_price_cached_per_million,
    api_price_output_per_million: override?.output_per_million ?? cs.api_price_output_per_million,
  };
}

function usageMetricValue(p, metric, settings) {
  const d = derivedMetrics(p);
  switch (metric) {
    case "tokens": return p.total_tokens || 0;
    case "gen_tps": return d.genTps ?? 0;
    case "prefill_tps": return d.prefillTps ?? 0;
    case "hit_rate": return d.hitRate ?? 0;
    case "requests": return d.requests;
    case "inference_seconds": return d.inferenceSeconds;
    case "busy_seconds": return p.busy_seconds ?? d.inferenceSeconds;
    case "electricity": return intervalCosts(p, settings)?.electricity ?? 0;
    case "api_cost": return intervalCosts(p, settings)?.api ?? 0;
    default: return 0;
  }
}

function syncUsageNav() {
  // Lifetime always spans first record to now, so shifting or
  // resetting would only produce meaningless ranges; disable the
  // navigation controls for it and re-enable them otherwise
  const lifetime = state.usageView?.kind === "period" && state.usageView.period === "lifetime";
  for (const id of ["usage-prev", "usage-next", "usage-now"]) {
    const el = $(id);
    if (!el) continue;
    el.disabled = lifetime;
    el.title = lifetime ? "Lifetime always covers all recorded data" : "";
  }
}

function renderUsageChart(data) {
  const canvas = $("usage-chart");
  const view = state.usageView;
  if (!canvas || !view) return;
  syncUsageNav();
  if (view.kind === "period" && view.period === "lifetime" && !view.granularity && data.first_record) {
    // Dynamic lifetime resolution from the recorded span
    view.granularity = granularityForSpan(Date.now() - data.first_record * 1000);
    state.usageFetchedAt = 0;
    fetchUsage(true);
    return;
  }
  const granularity = view.granularity || data.granularity || "day";
  const metric = view.metric || "tokens";
  if ($("usage-metric").value !== metric) $("usage-metric").value = metric;
  const settings = usageCostSettings(data);
  const byStart = new Map((data.series || []).map((p) => [p.bucket_start, p]));
  const nowSec = Math.floor(Date.now() / 1000);
  let intervals;
  if (data.first_record === null || data.first_record === undefined) {
    // No records at all: show an empty state instead of inventing
    // intervals from the Unix epoch
    intervals = [];
  } else if (view.kind === "period") {
    const t = data.totals;
    // Lifetime starts at epoch 0; never draw intervals before the first record
    const from = Math.max(Math.floor(t.period_start), Math.floor(data.first_record));
    intervals = intervalSequence(from, Math.floor(t.period_end), granularity);
  } else {
    intervals = intervalSequence(Math.floor(view.start / 1000), Math.floor(view.end / 1000), granularity);
  }
  const firstRecord = data.first_record;
  const rows = intervals.map((iv) => ({
    ...iv,
    point: byStart.get(iv.start) || null,
    future: iv.start >= nowSec,
    // Unrecorded only when the whole interval ends at or before the
    // first record; the interval containing the first record must
    // draw its bar (iv.start can precede firstRecord by alignment)
    unrecorded: firstRecord !== null && firstRecord !== undefined && iv.end <= firstRecord,
  }));
  // Legend (token view only)
  const legend = $("usage-legend");
  if (metric === "tokens") {
    legend.hidden = false;
    legend.replaceChildren(
      ...USAGE_SERIES.map((s) =>
        el("button", {
          type: "button",
          class: "usage-legend-item" + (view.hidden.has(s.key) ? " off" : ""),
          title: view.hidden.has(s.key) ? `Show ${s.label}` : `Hide ${s.label}`,
          onclick: () => {
            if (view.hidden.has(s.key)) view.hidden.delete(s.key);
            else view.hidden.add(s.key);
            renderUsageChart(data);
          },
        },
          el("span", { class: "usage-legend-swatch", style: `background:${s.color}` }),
          s.label,
        ),
      ),
    );
  } else {
    legend.hidden = true;
  }
  // Range label and breadcrumb
  const first = rows[0];
  const last = rows[rows.length - 1];
  $("usage-range-label").textContent = first && last
    ? `${intervalTitle(first.start, granularity)}${first.start !== last.start ? ` – ${intervalTitle(last.start, granularity)}` : ""}`
    : (data.first_record === null || data.first_record === undefined ? "No data yet" : "");
  const crumb = $("usage-breadcrumb");
  if (view.back.length) {
    crumb.hidden = false;
    crumb.replaceChildren(
      el("button", { type: "button", class: "link-button", onclick: usageChartBack }, "← Back"),
      el("span", { class: "muted" }, ` · ${view.back.length} level${view.back.length === 1 ? "" : "s"} back`),
    );
  } else {
    crumb.hidden = true;
  }
  drawUsageBars(canvas, rows, granularity, metric, settings, view, data);
}

function drawUsageBars(canvas, rows, granularity, metric, settings, view, data) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const pad = { left: 52, right: 10, top: 10, bottom: 26 };
  if (rows.length === 0) {
    ctx.fillStyle = cssVar("--fg-muted", "#888");
    ctx.font = `13px ${cssVar("--sans", "sans-serif")}`;
    ctx.textAlign = "center";
    ctx.fillText("No data yet", width / 2, height / 2);
    canvas._usageRows = rows;
    canvas._usageGeometry = { pad, slot: 0, barW: 0, granularity, metric, settings, view, data };
    return;
  }
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const slot = rows.length ? plotW / rows.length : plotW;
  const barW = Math.min(36, Math.max(2, slot * 0.72));
  const values = rows.map((r) => (r.point ? usageMetricValue(r.point, metric, settings) : 0));
  const peak = Math.max(1, ...values);
  const { ticks, top } = niceTicks(peak, 4);
  const y = (v) => pad.top + plotH * (1 - v / top);
  const fg = cssVar("--fg", "#111");
  const muted = cssVar("--fg-muted", "#888");
  const border = cssVar("--border", "rgba(0,0,0,0.12)");
  ctx.font = `11px ${cssVar("--sans", "sans-serif")}`;
  for (const tick of ticks) {
    const yy = y(tick);
    ctx.strokeStyle = border;
    ctx.beginPath();
    ctx.moveTo(pad.left, yy);
    ctx.lineTo(pad.left + plotW, yy);
    ctx.stroke();
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
      ctx.fillText(fmtAxis(tick, metric), pad.left - 6, yy + 4);
  }
  ctx.textAlign = "center";
  const stride = thinStride(rows.length, Math.max(4, Math.floor(plotW / 56)));
  rows.forEach((row, i) => {
    const x = pad.left + i * slot + (slot - barW) / 2;
    const base = pad.top + plotH;
    if (row.future) {
      ctx.strokeStyle = muted;
      ctx.setLineDash([3, 3]);
      ctx.strokeRect(x, y(0), barW, 1);
      ctx.setLineDash([]);
    } else if (row.unrecorded) {
      ctx.fillStyle = muted;
      ctx.globalAlpha = 0.18;
      ctx.fillRect(x, base - 3, barW, 3);
      ctx.globalAlpha = 1;
    } else if (!row.point) {
      ctx.strokeStyle = border;
      ctx.strokeRect(x, base - 3, barW, 3);
    } else if (metric === "tokens") {
      let cursor = base;
      for (const s of USAGE_SERIES) {
        if (view.hidden.has(s.key)) continue;
        const h = (row.point[s.key] || 0) / top * plotH;
        if (h <= 0) continue;
        const topEdge = cursor - h;
        ctx.fillStyle = s.color;
        if (s === USAGE_SERIES[USAGE_SERIES.length - 1] || USAGE_SERIES.slice(USAGE_SERIES.indexOf(s) + 1).every((later) => view.hidden.has(later.key) || !(row.point[later.key] || 0))) {
          roundBarTop(ctx, x, topEdge, barW, h, Math.min(4, barW / 2));
        } else {
          ctx.fillRect(x, topEdge, barW, h);
        }
        cursor = topEdge;
      }
    } else {
      const v = usageMetricValue(row.point, metric, settings);
      ctx.fillStyle = cssVar("--accent", "#c2410c");
      roundBarTop(ctx, x, y(v), barW, base - y(v), Math.min(4, barW / 2));
    }
    if (i % stride === 0) {
      ctx.fillStyle = muted;
      ctx.fillText(intervalLabel(row.start, granularity), x + barW / 2, base + 16);
    }
  });
  canvas._usageRows = rows;
  canvas._usageGeometry = { pad, slot, barW, granularity, metric, settings, view, data };
}

function roundBarTop(ctx, x, top, w, h, r) {
  if (h <= 0) return;
  ctx.beginPath();
  ctx.moveTo(x, top + h);
  ctx.lineTo(x, top + r);
  ctx.arcTo(x, top, x + r, top, r);
  ctx.lineTo(x + w - r, top);
  ctx.arcTo(x + w, top, x + w, top + r, r);
  ctx.lineTo(x + w, top + h);
  ctx.closePath();
  ctx.fill();
}

function usageChartBack() {
  const view = state.usageView;
  const prev = view.back.pop();
  if (!prev) return;
  state.usageView = prev;
  state.usageFetchedAt = 0;
  fetchUsage(true);
}

function usageDrill(row) {
  const view = state.usageView;
  const finer = drillTarget(view.granularity || "day");
  if (!finer) return;
  const parent = { ...view, back: [...view.back, view] };
  state.usageView = {
    kind: "drill",
    start: row.start * 1000,
    end: row.end * 1000,
    granularity: finer,
    metric: view.metric,
    hidden: view.hidden,
    back: parent.back,
  };
  state.usageFetchedAt = 0;
  fetchUsage(true);
}

function usageShowTooltip(canvas, row, event) {
  const tip = $("usage-tooltip");
  const geo = canvas._usageGeometry;
  if (!row || !row.point) {
    tip.hidden = true;
    return;
  }
  const p = row.point;
  const d = derivedMetrics(p);
  const costs = intervalCosts(p, geo.settings);
  const fmt = (n) => n.toLocaleString();
  const rows = [
    ["Total tokens", fmt(p.total_tokens || 0)],
    ["Input", fmt(p.input_tokens || 0)],
    ["Cached VRAM", fmt(p.cached_vram || 0)],
    ["Cached RAM", fmt(p.cached_ram || 0)],
    ["Cached SSD", fmt(p.cached_disk || 0)],
    ["Uncached", fmt(p.uncached || 0)],
    ["Output", fmt(p.output_tokens || 0)],
    ["Recomputed", fmt(p.recomputed_prefill || 0)],
    ["Cache hit rate", d.hitRate === null ? "–" : `${Math.round(d.hitRate * 100)}%`],
    ["Requests", `${fmt(p.requests || 0)} completed · ${fmt(p.failed || 0)} failed · ${fmt(p.aborted || 0)} aborted`],
    ["Prefill", d.prefillTps === null ? "–" : `${fmtRate(d.prefillTps)} T/s`],
    ["Generation", d.genTps === null ? "–" : `${fmtRate(d.genTps)} T/s`],
    ["Inference time (summed)", fmtDurationShared(d.inferenceSeconds)],
    ["Busy time (overlap-free)", fmtDurationShared(p.busy_seconds ?? d.inferenceSeconds)],
  ];
  if (costs?.electricity != null) {
    rows.push(["Electricity (est.)", `${costs.electricity.toFixed(2)} (${costs.kwh.toFixed(3)} kWh)`]);
  }
  if (costs?.api != null) {
    rows.push(["API cost (est.)", costs.api.toFixed(2)]);
  }
  tip.replaceChildren(
    el("div", { class: "usage-tooltip-title" }, intervalTitle(row.start, geo.granularity)),
    el("dl", { class: "usage-tooltip-rows" },
      ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
  );
  tip.hidden = false;
  const card = canvas.closest(".card");
  const cardRect = card.getBoundingClientRect();
  const canvasRect = canvas.getBoundingClientRect();
  const tipRect = tip.getBoundingClientRect();
  let left = canvasRect.left - cardRect.left + (event?.clientX ? event.clientX - cardRect.left : canvasRect.width / 2);
  // Prefer above the chart, but flip below when there is no room
  // above (avoids covering the period/model controls)
  const above = canvasRect.top - cardRect.top - tipRect.height - 8;
  const below = canvasRect.bottom - cardRect.top + 8;
  let top = above >= 4 ? above
    : Math.min(below, cardRect.height - tipRect.height - 4);
  left = Math.max(4, Math.min(left - tipRect.width / 2, cardRect.width - tipRect.width - 4));
  top = Math.max(4, top);
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function usageCanvasEvent(event) {
  const canvas = $("usage-chart");
  const geo = canvas._usageGeometry;
  if (!geo || !canvas._usageRows) return;
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX ?? event.touches?.[0]?.clientX ?? 0) - rect.left;
  const y = (event.clientY ?? event.touches?.[0]?.clientY ?? 0) - rect.top;
  const index = Math.floor((x - geo.pad.left) / geo.slot);
  const row = canvas._usageRows[index];
  if (!row || y < geo.pad.top || y > geo.pad.top + (canvas.clientHeight - geo.pad.top - geo.pad.bottom)) {
    $("usage-tooltip").hidden = true;
    return;
  }
  usageShowTooltip(canvas, row, event);
}

function usageCanvasClick(event) {
  const canvas = $("usage-chart");
  const geo = canvas._usageGeometry;
  if (!geo || !canvas._usageRows) return;
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX ?? event.touches?.[0]?.clientX ?? 0) - rect.left;
  const index = Math.floor((x - geo.pad.left) / geo.slot);
  const row = canvas._usageRows[index];
  if (row && row.point) usageDrill(row);
}

function usageShowCustomError(message) {
  const error = $("usage-custom-error");
  error.textContent = message;
  error.hidden = !message;
}

function usageApplyCustom() {
  const start = $("usage-start").value;
  const end = $("usage-end").value;
  if (!start || !end || new Date(end) <= new Date(start)) {
    usageShowCustomError("Pick a start date before the end date for a custom range.");
    return false;
  }
  state.usageCustom = { start, end };
  state.usageLastCustom = { start, end };
  state.usagePeriod = "custom";
  $("usage-period").value = "custom";
  usageShowCustomError("");
  usageResetView();
  return true;
}

function bindUsageControls() {
  $("usage-toggle").addEventListener("click", () => setUsageExpanded(!state.usageExpanded));
  $("usage-body").hidden = !state.usageExpanded;
  $("usage-toggle").setAttribute("aria-expanded", String(state.usageExpanded));
  $("usage-models-toggle").addEventListener("click", () => setUsageModelsExpanded(!state.usageModelsExpanded));
  $("usage-models-body").hidden = !state.usageModelsExpanded;
  $("usage-models-toggle").setAttribute("aria-expanded", String(state.usageModelsExpanded));
  $("usage-period").addEventListener("change", (e) => {
    if (e.target.value === "custom") {
      if (state.usageLastCustom) {
        $("usage-start").value = state.usageLastCustom.start;
        $("usage-end").value = state.usageLastCustom.end;
      }
      if (!usageApplyCustom()) {
        // Keep the previously active period when no valid range is set
        $("usage-period").value = state.usagePeriod;
      }
      return;
    }
    state.usagePeriod = e.target.value;
    state.usageLastPeriod = e.target.value;
    state.usageCustom = null;
    usageShowCustomError("");
    usageResetView();
  });
  $("usage-model").addEventListener("change", (e) => {
    state.usageModel = e.target.value;
    usageResetView();
  });
  $("usage-custom-btn").addEventListener("click", usageApplyCustom);
  $("usage-metric").addEventListener("change", (e) => {
    if (state.usageView) state.usageView.metric = e.target.value;
    if (state.usage) renderUsageChart(state.usage);
  });
  $("usage-prev").addEventListener("click", () => usageShift(-1));
  $("usage-next").addEventListener("click", () => usageShift(1));
  $("usage-now").addEventListener("click", () => {
    if (state.usagePeriod === "custom") {
      state.usagePeriod = state.usageLastPeriod;
      $("usage-period").value = state.usagePeriod;
      usageShowCustomError("");
    }
    state.usageCustom = null;
    usageResetView();
  });
  // Lifetime is always first-record-to-now: navigation is disabled
  // for it and re-enabled for every other period (see renderUsageChart)
  syncUsageNav();
  const canvas = $("usage-chart");
  canvas.addEventListener("mousemove", (e) => usageCanvasEvent(e));
  canvas.addEventListener("touchstart", (e) => usageCanvasEvent(e), { passive: true });
  canvas.addEventListener("mouseleave", () => { $("usage-tooltip").hidden = true; });
  canvas.addEventListener("click", usageCanvasClick);
}

function usageShift(direction) {
  const view = state.usageView;
  // Lifetime always spans first record to now; shifting would invent
  // ranges before the first record or far in the future
  if (view.kind === "period" && view.period === "lifetime") return;
  if (view.kind === "period" && state.usage?.totals) {
    // Previous/next instance of the same period (previous day, week, …)
    const start = state.usage.totals.period_start * 1000;
    const end = state.usage.totals.period_end * 1000;
    const span = end - start;
    state.usageView = {
      kind: "custom",
      start: start + direction * span,
      end: end + direction * span,
      granularity: state.usage.granularity || view.granularity || "day",
      metric: view.metric,
      hidden: view.hidden,
      back: view.back,
    };
  } else {
    const span = view.end - view.start;
    state.usageView = { ...view, start: view.start + direction * span, end: view.end + direction * span };
  }
  state.usageFetchedAt = 0;
  fetchUsage(true);
}

function jobProgress(job) {
  if (job.stage === "prefill" || job.stage === "queued") {
    const total = Math.max(job.prompt_tokens, 1);
    return {
      fraction: job.prefill_tokens / total,
      text: `${job.prefill_tokens.toLocaleString()} / ${job.prompt_tokens.toLocaleString()} prompt` + (job.cached_tokens ? `, ${job.cached_tokens.toLocaleString()} cached` : ""),
    };
  }
  if (job.stage === "resuming") {
    return {
      fraction: job.resume_total ? job.resume_tokens / job.resume_total : 0,
      text: `${job.gen_tokens.toLocaleString()} tokens · restoring ${job.resume_tokens.toLocaleString()} / ${job.resume_total.toLocaleString()}`,
    };
  }
  return { fraction: null, text: `${job.gen_tokens.toLocaleString()} tokens · prompt ${job.prompt_tokens.toLocaleString()}` };
}

function jobRow(job, finished = false) {
  const progress = jobProgress(job);
  const speed = job.stage === "waiting" ? `waiting ${fmtDuration(job.waiting_for)}` : job.tokens_per_second ? `${fmtRate(job.tokens_per_second)} T/s` : "";
  const stage = finished ? job.finish_reason || "ended" : STAGE_LABELS[job.stage] || job.stage;
  const selected = state.inspect?.id === job.request_id;
  // Reading a request's text needs the admin key, and the server to keep it
  const admin = state.permission === "admin";
  const inspectable = admin && state.status?.job_text !== false;

  return el(
    "div",
    {
      class: `job stage-${finished ? "finished" : job.stage}` + (selected ? " selected" : "") + (inspectable ? " inspectable" : ""),
      onclick: inspectable ? () => inspectJob(job.request_id) : undefined,
      title: inspectable ? "Show this request's text" : admin ? "This server doesn't keep request text" : undefined,
    },
    el("div", { class: "job-label" }, job.label),
    el("span", { class: `stage-badge stage-${finished ? `finish-${stage}` : job.stage}` }, stage),
    el(
      "div",
      { class: "job-progress" },
      progress.fraction !== null && !finished
        ? el("div", { class: "progress mini" }, el("div", { style: `width:${Math.min(progress.fraction, 1) * 100}%` }))
        : null,
      el("span", { class: "muted" }, finished ? `${job.gen_tokens.toLocaleString()} tokens · prompt ${job.prompt_tokens.toLocaleString()}` : progress.text),
    ),
    el("span", { class: "job-speed" }, finished ? "" : speed),
    el("span", { class: "job-time muted" }, fmtDuration(job.duration)),
    el(
      "div",
      { class: "job-actions" },
      job.can_cancel
        ? el(
            "button",
            {
              type: "button",
              class: "icon-button small danger",
              title: "Cancel this request",
              "aria-label": `Cancel ${job.label}`,
              onclick: (e) => {
                e.stopPropagation();
                cancelJob(job);
              },
            },
            icon("stop"),
          )
        : null,
    ),
  );
}

function renderJobs() {
  const jobs = state.status?.jobs || [];
  $("jobs-count").textContent = jobs.length ? `${jobs.length} in progress` : "";
  $("jobs").replaceChildren(...(jobs.length ? jobs.map((j) => jobRow(j)) : [el("p", { class: "muted empty" }, "No requests in progress")]));

  const recent = state.status?.recent || [];
  $("recent").replaceChildren(...(recent.length ? recent.map((j) => jobRow(j, true)) : [el("p", { class: "muted empty" }, "Nothing yet")]));
}

function renderBackendVersion() {
  const backend = state.status?.backend;
  const label = $("backend-version");
  if (!backend?.version) {
    label.replaceChildren();
    return;
  }
  label.replaceChildren(
    `${backend.name} ${backend.version}`,
    backend.commit ? el("code", { title: "Running from a source checkout at this commit" }, ` · ${backend.commit}`) : null,
  );
}

function renderLive() {
  renderBackendVersion();
  renderTiles();
  renderCharts();
  renderCache();
  renderJobs();
}

async function cancelJob(job) {
  if (!confirm(`Cancel ${job.label}?\n\nThe client gets the text generated so far, with finish_reason "abort".`)) return;
  try {
    await api(`/v1/status/jobs/${encodeURIComponent(job.request_id)}/cancel`, { method: "POST" });
  } catch (e) {
    alert(e.message);
  }
  poll();
}

// ---------------------------------------------------------------------------
// Inspector

function findJob(id) {
  return state.status?.jobs.find((j) => j.request_id === id) || state.status?.recent.find((j) => j.request_id === id) || null;
}

function inspectJob(id) {
  if (state.inspect?.id === id || state.permission !== "admin" || state.status?.job_text === false) return;
  state.inspect = { id, text: "", length: 0, finished: false, prompt: null };
  $("inspector").hidden = false;
  $("inspect-text").textContent = "";
  $("inspect-prompt").textContent = "";
  $("inspect-prompt-details").open = false;
  renderInspector();
  renderJobs();
  pollInspect();
  $("inspector").scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function closeInspector() {
  state.inspect = null;
  $("inspector").hidden = true;
  renderJobs();
}

async function pollInspect() {
  const inspect = state.inspect;
  if (!inspect || inspect.finished) return;
  try {
    const data = await (await api(`/v1/status/jobs/${encodeURIComponent(inspect.id)}?offset=${inspect.length}`)).json();
    if (state.inspect !== inspect) return;

    const pane = $("inspect-text");
    const atBottom = pane.scrollHeight - pane.scrollTop - pane.clientHeight < 40;
    if (data.offset === inspect.length && data.text) {
      inspect.text += data.text;
      pane.append(data.text);
    }
    inspect.length = data.text_length;
    inspect.finished = data.finished;
    if (atBottom) pane.scrollTop = pane.scrollHeight;
  } catch (e) {
    // Finished too long ago to be kept
    if (e.status === 404) inspect.finished = true;
    inspect.error = e.message;
  }
  renderInspector();
}

// The prompt is only fetched when its section is opened, since it can be long
async function loadPrompt() {
  const inspect = state.inspect;
  if (!inspect || inspect.prompt !== null) return;
  $("inspect-prompt").textContent = "Loading…";
  try {
    const data = await (await api(`/v1/status/jobs/${encodeURIComponent(inspect.id)}?offset=${inspect.length}&prompt=true`)).json();
    if (state.inspect !== inspect) return;
    inspect.prompt = data.prompt || "";
    $("inspect-prompt").textContent = inspect.prompt;
  } catch (e) {
    if (state.inspect === inspect) $("inspect-prompt").textContent = e.message;
  }
}

function renderInspector() {
  const inspect = state.inspect;
  if (!inspect) return;
  const job = findJob(inspect.id);
  $("inspect-label").textContent = job?.label || inspect.id;

  const parts = [];
  if (job) {
    const stage = job.stage === "finished" ? `finished (${job.finish_reason || "ended"})` : STAGE_LABELS[job.stage] || job.stage;
    parts.push(stage, `${job.gen_tokens.toLocaleString()} tokens`, `prompt ${job.prompt_tokens.toLocaleString()} tokens`, fmtDuration(job.duration));
  } else if (inspect.error) {
    parts.push(inspect.error);
  }
  if (!inspect.text && !inspect.finished) parts.push("no text yet");
  $("inspect-meta").textContent = parts.filter(Boolean).join(" · ");
  $("inspect-cancel").hidden = !job?.can_cancel;
}

// ---------------------------------------------------------------------------
// Connection

async function checkConnection() {
  const pill = $("connection-state");
  try {
    const data = await (await api("/v1/auth/permission")).json();
    state.permission = data.permission;
    pill.textContent = data.permission;
    pill.className = "pill" + (data.permission === "admin" ? " ok" : "");
    applyPermission();
    return true;
  } catch (e) {
    state.permission = null;
    pill.textContent = e.status === 401 ? "no key" : "offline";
    pill.className = "pill bad";
    applyPermission();
    return e;
  }
}

// Without the admin key the page shows only the live status: no models panel,
// and requests can't be inspected or cancelled
function applyPermission() {
  const admin = state.permission === "admin";
  document.body.classList.toggle("api-only", !admin);
  if (!admin && state.inspect) closeInspector();
}

function openConnectionDialog(message = "") {
  const dialog = $("connection-dialog");
  if (dialog.open) return;
  $("conn-url").value = settings.baseUrl;
  $("conn-key").value = settings.apiKey;
  $("conn-result").textContent = message;
  $("conn-result").classList.toggle("error", !!message);
  dialog.showModal();
}

async function connect() {
  const result = await checkConnection();
  if (result !== true) {
    openConnectionDialog(result.status === 401 ? "The server needs an API key." : `Could not reach the server: ${result.message}`);
  }
  if (state.permission === "admin") await loadSchema();
  await refreshModels();
  poll();
}

// ---------------------------------------------------------------------------
// Startup

// The tooltip for an option's name: the name in full, since a long one is cut
// short in its column, then the description. A native title can't set the
// name apart
function showOptionTip(label) {
  const found = fieldByKey(label.dataset.tip);
  if (!found) return;
  const tip = $("option-tip");
  tip.replaceChildren(
    el("strong", {}, found.field.name),
    found.field.description ? el("div", {}, found.field.description) : null,
  );
  tip.hidden = false;

  // Below the name, or above it near the bottom of the window, kept on screen
  const rect = label.getBoundingClientRect();
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  const left = Math.max(8, Math.min(rect.left, window.innerWidth - width - 8));
  const below = rect.bottom + 6;
  tip.style.left = `${left}px`;
  tip.style.top = `${below + height > window.innerHeight - 8 ? rect.top - height - 6 : below}px`;
}

function hideOptionTip() {
  $("option-tip").hidden = true;
}

function bindEvents() {
  $("options-form").addEventListener("mouseover", (e) => {
    const label = e.target.closest("label[data-tip]");
    if (label) showOptionTip(label);
  });
  $("options-form").addEventListener("mouseout", (e) => {
    if (e.target.closest("label[data-tip]")) hideOptionTip();
  });
  $("models-pane").addEventListener("scroll", hideOptionTip, { passive: true });

  $("refresh-models").addEventListener("click", refreshModels);
  $("refresh-loras").addEventListener("click", refreshLoras);
  $("apply-loras").addEventListener("click", applyLoras);
  $("unload-loras").addEventListener("click", unloadLoras);
  $("model-filter").addEventListener("input", () => {
    // A selection the filter hides would otherwise beat the typed path
    const filter = $("model-filter").value.trim().toLowerCase();
    if (state.selectedModel && !state.selectedModel.toLowerCase().includes(filter)) state.selectedModel = null;
    renderModelList();
    syncOptions();
  });
  $("load-model").addEventListener("click", loadModel);
  $("unload-model").addEventListener("click", unloadModel);
  $("save-options").addEventListener("click", saveOptions);
  $("copy-options").addEventListener("click", copyOptions);
  $("paste-options").addEventListener("click", pasteOptions);
  $("reset-edits").addEventListener("click", () => {
    edits.delete(state.configTarget);
    renderOptions();
  });

  $("only-set").checked = view.onlySet;
  $("only-set").addEventListener("change", () => {
    view.onlySet = $("only-set").checked;
    save("status-view", view);
    renderOptions();
  });
  $("show-descriptions").checked = view.descriptions;
  $("show-descriptions").addEventListener("change", () => {
    view.descriptions = $("show-descriptions").checked;
    save("status-view", view);
    renderOptions();
  });

  $("inspect-close").addEventListener("click", closeInspector);
  $("inspect-copy").addEventListener("click", async () => {
    await copyText(state.inspect?.text || "");
    $("inspect-copy").textContent = "Copied";
    setTimeout(() => ($("inspect-copy").textContent = "Copy"), 1200);
  });
  $("inspect-cancel").addEventListener("click", () => {
    const job = findJob(state.inspect?.id);
    if (job) cancelJob(job);
  });
  $("inspect-prompt-details").addEventListener("toggle", () => {
    if ($("inspect-prompt-details").open) loadPrompt();
  });

  $("open-connection").addEventListener("click", () => openConnectionDialog());
  $("conn-cancel").addEventListener("click", () => $("connection-dialog").close("cancel"));
  $("connection-form").addEventListener("submit", (e) => {
    e.preventDefault();
    settings.baseUrl = $("conn-url").value.trim();
    settings.apiKey = $("conn-key").value.trim();
    save("settings", settings);
    $("connection-dialog").close();
    connect();
  });

  $("theme-select").replaceChildren(...window.tabbyTheme.THEMES.map((t) => el("option", { value: t.id }, t.label)));
  $("theme-select").value = settings.theme;
  $("theme-select").addEventListener("change", () => {
    settings.theme = $("theme-select").value;
    save("settings", settings);
    applyTheme();
    renderCharts();
  });

  // Another tab may have loaded a model, or changed the connection or theme
  window.addEventListener("storage", (e) => {
    if (e.key === STORE + MODEL_CHANGED_KEY) refreshModels();
    if (e.key === STORE + COPIED_OPTIONS_KEY) updateModelButtons();
    if (e.key === STORE + "settings") {
      Object.assign(settings, load("settings", {}));
      applyTheme();
      $("theme-select").value = settings.theme;
    }
  });
  window.addEventListener("resize", renderCharts);
  document.addEventListener("visibilitychange", () => !document.hidden && poll());
}

async function init() {
  takeKeyFromLink();
  applyTheme();
  bindEvents();
  bindUsageControls();
  renderModelInfo();
  renderLive();
  await connect();
}

init();
