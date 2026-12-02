"use strict";

const dashboard = document.querySelector(".dashboard");
const maxUpload = Number(dashboard.dataset.maxUpload);
const tabs = [...document.querySelectorAll(".lab-tab")];
const panels = [...document.querySelectorAll(".workspace")];
const requestHeader = { "X-Lab-Request": "1" };
const palette = [
  [20, 37, 79],
  [36, 87, 160],
  [34, 153, 176],
  [142, 218, 190],
  [251, 232, 147],
];

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function image(url, alt, className) {
  const img = element("img", className);
  img.alt = alt;
  img.src = url;
  return img;
}

function player(url, label) {
  const video = element("video", "player");
  video.controls = true;
  video.playsInline = true;
  video.preload = "metadata";
  video.setAttribute("aria-label", label);
  video.src = url;
  return video;
}

function releaseMedia(parent) {
  for (const video of parent.querySelectorAll("video")) {
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
  parent.replaceChildren();
}

function selectTab(index, focus = false) {
  tabs.forEach((tab, position) => {
    const active = position === index;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    panels[position].hidden = !active;
    if (!active) for (const video of panels[position].querySelectorAll("video")) video.pause();
  });
  if (focus) tabs[index].focus();
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(index));
  tab.addEventListener("keydown", (event) => {
    const positions = {
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      ArrowRight: (index + 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    };
    if (Object.hasOwn(positions, event.key)) {
      event.preventDefault();
      selectTab(positions[event.key], true);
    }
  });
});

function mediaUrl(id, name) {
  return "/api/jobs/" + id + "/media/" + encodeURIComponent(name);
}

async function jobRequest(id, options = {}) {
  const response = await fetch("/api/jobs/" + id, { cache: "no-store", ...options });
  const type = response.headers.get("content-type") || "";
  const body = type.includes("application/json") ? await response.json() : null;
  if (!response.ok || !body) throw new Error(body?.error || "The local server could not handle this request.");
  return body;
}

function removeJob(id) {
  return fetch("/api/jobs/" + id, {
    method: "DELETE", headers: requestHeader, keepalive: true,
  }).then((response) => {
    if (!response.ok) throw new Error("Could not clear the run on the local server.");
  });
}

function secondsLabel(seconds, digits = 1) {
  const units = 10 ** digits;
  const ticks = Math.round(seconds * units);
  const minutes = Math.floor(ticks / (60 * units));
  const remainder = ((ticks % (60 * units)) / units).toFixed(digits);
  return String(minutes).padStart(2, "0") + ":" + remainder.padStart(digits ? digits + 3 : 2, "0");
}

function scoreLabel(score) {
  const line = element("p", "score", "Similarity ");
  line.append(element("strong", "", score.toFixed(6)));
  return line;
}

function queryFigure(media, label, video = false) {
  const figure = element("figure", video ? "query-figure video-query" : "query-figure");
  figure.append(media, element("figcaption", "", label));
  return figure;
}

function imageResults(result, url, filename) {
  const grid = element("div", "result-grid image-grid");
  for (const hit of result.hits) {
    const card = element("article", "result-card");
    card.append(
      element("div", "rank", "#" + hit.rank),
      image(url(hit.asset), "Gallery image " + hit.id, "result-photo"),
      element("h3", "result-id", hit.id),
      scoreLabel(hit.score),
    );
    grid.append(card);
  }
  return [
    queryFigure(image(url(result.query), "Query image"), "Query image · " + filename),
    grid,
  ];
}

function colorFor(value, low, high) {
  const range = high > low ? (value - low) / (high - low) : .5;
  const position = Math.min(palette.length - 1, Math.max(0, range * (palette.length - 1)));
  const index = Math.min(palette.length - 2, Math.floor(position));
  const from = palette[index];
  const to = palette[index + 1];
  const mix = position - index;
  return "rgb(" + from.map((channel, i) => Math.round(channel + mix * (to[i] - channel))).join(",") + ")";
}

function frameMap(hit, queryTimes, low, high) {
  const chart = element("div", "heatmap-chart");
  const canvas = element("canvas");
  const rows = hit.frame_map;
  canvas.width = hit.times.length;
  canvas.height = rows.length;
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "Frame similarity map for " + hit.id + ". Use arrow keys to inspect cells.");
  const context = canvas.getContext("2d");
  for (const [rowIndex, row] of rows.entries()) {
    for (const [columnIndex, value] of row.entries()) {
      context.fillStyle = colorFor(value, low, high);
      context.fillRect(columnIndex, rowIndex, 1, 1);
    }
  }

  const reading = element("output", "map-reading", rows.length + " query frames × " + canvas.width + " candidate frames");
  let row = 0;
  let column = 0;
  function showReading() {
    reading.textContent = "Query " + queryTimes[row].toFixed(3) + " s · Candidate " +
      hit.times[column].toFixed(3) + " s · " + rows[row][column].toFixed(4);
  }
  canvas.addEventListener("pointermove", (event) => {
    const bounds = canvas.getBoundingClientRect();
    row = Math.min(rows.length - 1, Math.max(0, Math.floor((event.clientY - bounds.top) / bounds.height * rows.length)));
    column = Math.min(canvas.width - 1, Math.max(0, Math.floor((event.clientX - bounds.left) / bounds.width * canvas.width)));
    showReading();
  });
  canvas.addEventListener("focus", showReading);
  canvas.addEventListener("keydown", (event) => {
    const shifts = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    if (!Object.hasOwn(shifts, event.key)) return;
    event.preventDefault();
    const [dy, dx] = shifts[event.key];
    row = Math.min(rows.length - 1, Math.max(0, row + dy));
    column = Math.min(canvas.width - 1, Math.max(0, column + dx));
    showReading();
  });
  chart.append(element("span", "heatmap-y", "Query time"), canvas, element("span", "heatmap-x", "Candidate time"));
  return [element("p", "heatmap-title", "Frame similarity map"), chart, reading];
}

function videoResults(result, url, filename) {
  const grid = element("div", "result-grid video-grid");
  let low = Infinity;
  let high = -Infinity;
  for (const hit of result.hits) {
    for (const row of hit.frame_map) {
      low = Math.min(low, ...row);
      high = Math.max(high, ...row);
    }
  }
  for (const hit of result.hits) {
    const card = element("article", "result-card");
    const heading = element("div", "video-card-heading");
    heading.append(element("span", "rank", "#" + hit.rank), element("h3", "result-id", hit.id), scoreLabel(hit.score));
    card.append(heading, player(url(hit.asset), "Candidate " + hit.id), ...frameMap(hit, result.query_times, low, high));
    grid.append(card);
  }
  let note = result.candidates + " candidates scored · " + result.query_times.length + " sampled query frames";
  if (result.excluded.length) note += " · Identical " + result.excluded.join(", ") + " excluded";
  const scale = element("span", "color-scale");
  scale.style.background = "linear-gradient(to right, " + palette.map((value) => "rgb(" + value.join(",") + ")").join(",") + ")";
  const legend = element("div", "map-legend");
  legend.append(element("span", "", "Shared frame-similarity scale"), element("span", "", low.toFixed(3)),
    scale, element("span", "", high.toFixed(3)));
  return [
    queryFigure(player(url(result.query), "Query video"), "Query video · " + filename, true),
    element("p", "result-note", note), legend, grid,
  ];
}

function statistic(label, value, detail) {
  const stat = element("div", "stat");
  const description = element("dd", "", value);
  description.append(element("small", "", detail));
  stat.append(element("dt", "", label), description);
  return stat;
}

function summaryTimeline(result, source) {
  const card = element("section", "detail-card section-card");
  card.append(element("h3", "", "Importance timeline"));
  const figure = element("figure", "timeline");
  const legend = element("figcaption", "timeline-labels");
  const score = element("span");
  score.append(element("i"), document.createTextNode("Frame importance"));
  const selected = element("span");
  selected.append(element("i", "selected"), document.createTextNode("Selected segment"));
  legend.append(score, selected);

  const canvas = element("canvas", "timeline-canvas");
  canvas.width = 1000;
  canvas.height = 160;
  canvas.setAttribute("aria-hidden", "true");
  const chart = element("div", "timeline-chart");
  const yAxis = element("div", "timeline-axis-y");
  const xAxis = element("div", "timeline-axis-x");
  for (const value of ["1.0", "0.5", "0.0"]) yAxis.append(element("span", "", value));
  const duration = result.original_seconds;
  for (const position of [0, .25, .5, .75, 1]) xAxis.append(element("span", "", secondsLabel(duration * position, 0)));
  chart.append(yAxis, canvas, xAxis);
  const controls = element("div", "timeline-controls");
  const label = element("label", "", "Source time");
  const range = element("input");
  range.type = "range";
  range.id = "summary-seek";
  range.min = "0";
  range.max = String(duration);
  range.step = ".01";
  range.value = "0";
  label.htmlFor = range.id;
  const reading = element("output");
  controls.append(label, range, reading);
  figure.append(legend, chart, controls);
  card.append(figure);

  const context = canvas.getContext("2d");
  const x = (time) => time * canvas.width / duration;
  const y = (value) => (1 - value) * (canvas.height - 4) + 2;
  function paint(time) {
    context.fillStyle = "#fbfdff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = "#c1e6da";
    for (const item of result.segments) {
      context.fillRect(x(item.source_start), 0, x(item.source_end - item.source_start), canvas.height);
    }
    context.strokeStyle = "#d5e1ee";
    context.lineWidth = 1;
    for (const value of [0, .25, .5, .75, 1]) {
      context.beginPath();
      context.moveTo(0, y(value));
      context.lineTo(canvas.width, y(value));
      context.stroke();
    }
    context.strokeStyle = "#2057c8";
    context.lineWidth = 1.7;
    context.beginPath();
    context.moveTo(0, y(result.scores[0]));
    for (let index = 1; index < result.times.length; index++) {
      context.lineTo(x(result.times[index]), y(result.scores[index - 1]));
      context.lineTo(x(result.times[index]), y(result.scores[index]));
    }
    context.lineTo(canvas.width, y(result.scores.at(-1)));
    context.stroke();
    context.strokeStyle = "#162d4e";
    context.beginPath();
    context.moveTo(x(time), 0);
    context.lineTo(x(time), canvas.height);
    context.stroke();
    const index = Math.max(0, result.times.findLastIndex((stamp) => stamp <= time));
    reading.textContent = secondsLabel(time, 2) + " · Score " + result.scores[index].toFixed(4);
  }
  function seek(time) {
    source.currentTime = time;
    range.value = String(time);
    paint(time);
  }
  range.addEventListener("input", () => seek(Number(range.value)));
  source.addEventListener("timeupdate", () => {
    range.value = String(source.currentTime);
    paint(source.currentTime);
  });
  canvas.addEventListener("click", (event) => {
    const bounds = canvas.getBoundingClientRect();
    seek(Math.min(duration, Math.max(0, (event.clientX - bounds.left) / bounds.width * duration)));
  });
  paint(0);
  return card;
}

function summaryFrames(result, url, source, summary) {
  const section = element("section", "detail-card section-card");
  const grid = element("div", "frame-grid");
  for (const frame of result.frames) {
    const button = element("button", "frame-card");
    button.type = "button";
    button.append(image(url(frame.asset), ""),
      element("span", "", "Source " + secondsLabel(frame.source_seconds)),
      element("span", "", "Summary " + secondsLabel(frame.summary_seconds)));
    button.addEventListener("click", () => {
      source.currentTime = frame.source_seconds;
      summary.currentTime = frame.summary_seconds;
    });
    grid.append(button);
  }
  section.append(element("h3", "", "Representative frames"), grid);
  return section;
}

function summarySegments(result, source, summary) {
  const section = element("section", "detail-card section-card");
  const heading = element("h3", "", "Selected segments");
  heading.id = "segments-title";
  const wrap = element("div", "table-wrap");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-labelledby", heading.id);
  const table = element("table", "segments");
  const head = table.createTHead().insertRow();
  for (const label of ["Segment", "Source range", "Summary range", "Frames", "Mean score"]) {
    const cell = element("th", "", label);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  for (const segment of result.segments) {
    const row = body.insertRow();
    row.insertCell().textContent = String(segment.id);
    for (const [video, start, end] of [
      [source, segment.source_start, segment.source_end], [summary, segment.summary_start, segment.summary_end],
    ]) {
      const button = element("button", "seek-button", secondsLabel(start, 2) + " – " + secondsLabel(end, 2));
      button.type = "button";
      button.addEventListener("click", () => { video.currentTime = start; });
      row.insertCell().append(button);
    }
    row.insertCell().textContent = String(segment.frames);
    row.insertCell().textContent = segment.score.toFixed(4);
  }
  wrap.append(table);
  section.append(heading, wrap);
  return section;
}

function summaryResults(result, url) {
  const original = player(url(result.original), "Original video");
  const summary = player(url(result.summary), "Summarized video");
  const players = element("div", "player-grid");
  for (const [video, title] of [[original, "Original video · " + result.id], [summary, "Summarized video"]]) {
    const figure = element("figure", "detail-card");
    figure.append(element("figcaption", "", title), video);
    players.append(figure);
  }
  const number = new Intl.NumberFormat("en-US");
  const stats = element("dl", "stats-grid");
  stats.append(
    statistic("Source duration", secondsLabel(result.original_seconds, 2), number.format(result.original_frames) + " frames"),
    statistic("Summary duration", secondsLabel(result.summary_seconds, 2), number.format(result.summary_frames) + " frames"),
    statistic("Frames retained", (result.summary_frames * 100 / result.original_frames).toFixed(2) + "%",
      number.format(result.budget) + " frames max · 15% budget"),
    statistic("Selected segments", result.segments.length, number.format(result.feature_rows) + " feature samples"),
  );
  return [players, stats, summaryTimeline(result, original), summaryFrames(result, url, original, summary),
    summarySegments(result, original, summary)];
}

function initializePanel(panel) {
  const module = panel.dataset.module;
  const allowed = panel.dataset.accept.split(",");
  const title = panel.querySelector(".workspace-title");
  const description = panel.querySelector(".workspace-description");
  const clear = panel.querySelector(".clear-button");
  const inputArea = panel.querySelector(".input-area");
  const drop = panel.querySelector(".drop-zone");
  const input = panel.querySelector(".file-input");
  const browse = panel.querySelector(".browse-button");
  const sample = panel.querySelector(".sample-button");
  const preview = panel.querySelector(".input-preview");
  const previewMedia = panel.querySelector(".preview-media");
  const filename = panel.querySelector(".filename");
  const previewNote = panel.querySelector(".preview-note");
  const run = panel.querySelector(".run-button");
  const notice = panel.querySelector(".notice");
  const noticeText = notice.querySelector(".notice-text");
  const spinner = notice.querySelector(".spinner");
  const noticeIcon = notice.querySelector(".notice-icon");
  const results = panel.querySelector(".results");
  let selection = null;
  let active = null;

  function notify(tone, message) {
    notice.dataset.tone = tone;
    noticeText.textContent = message;
    spinner.hidden = tone !== "working";
    noticeIcon.toggleAttribute("hidden", tone !== "success" && tone !== "error");
    noticeIcon.firstElementChild.setAttribute("href", tone === "success" ? "#icon-check" : "#icon-error");
  }

  function retireRun() {
    if (!active) return Promise.resolve();
    active.controller.abort();
    window.clearTimeout(active.timer);
    const id = active.id;
    active = null;
    return removeJob(id);
  }

  function reset(focus = false) {
    releaseMedia(previewMedia);
    releaseMedia(results);
    retireRun().catch((error) => {
      if (!selection && !active) {
        notify("error", error.message);
        clear.hidden = false;
      }
    });
    if (selection && !selection.sample) URL.revokeObjectURL(selection.url);
    selection = null;
    input.value = "";
    inputArea.hidden = false;
    drop.hidden = false;
    preview.hidden = true;
    results.hidden = true;
    clear.hidden = true;
    clear.title = "Clear input and results";
    clear.setAttribute("aria-label", clear.title);
    title.textContent = title.dataset.title;
    description.hidden = false;
    notify("idle", panel.dataset.placeholder);
    if (focus) browse.focus();
  }

  function choose(file, useSample = false) {
    reset();
    if (!useSample) {
      const suffix = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
      if (!allowed.includes(suffix) || !file.size || file.size > maxUpload) {
        const message = file.size > maxUpload ? "Choose a file no larger than 100 MB." :
          !file.size ? "This file is empty. Choose another file." :
          "Choose a file in one of the formats shown above.";
        notify("error", message);
        clear.hidden = false;
        return;
      }
    }
    const chosen = {
      sample: useSample, file, name: useSample ? panel.dataset.sampleName : file.name,
      url: useSample ? panel.dataset.sampleUrl : URL.createObjectURL(file),
    };
    selection = chosen;
    const media = module === "image" ? image(chosen.url, "Query image preview") : player(chosen.url, "Video input preview");
    previewNote.hidden = true;
    previewMedia.hidden = false;
    media.addEventListener("error", () => {
      if (selection !== chosen || !previewMedia.contains(media)) return;
      previewMedia.hidden = true;
      previewNote.hidden = false;
      previewNote.textContent = chosen.sample ? "The sample preview could not be loaded." :
        "The browser could not preview this file. Run the lab to validate it.";
    }, { once: true });
    previewMedia.append(media);
    filename.textContent = chosen.name;
    run.hidden = false;
    run.disabled = false;
    drop.hidden = true;
    preview.hidden = false;
    clear.hidden = false;
    notify("idle", panel.dataset.placeholder);
    run.focus();
  }

  function showResult(result, job, chosen) {
    const url = (name) => mediaUrl(job.id, name);
    const content = {
      image: () => imageResults(result, url, chosen.name),
      video: () => videoResults(result, url, chosen.name),
      summary: () => summaryResults(result, url),
    }[module]();
    releaseMedia(previewMedia);
    if (!chosen.sample) URL.revokeObjectURL(chosen.url);
    title.textContent = module === "summary" ? "Summary Results" : "Retrieval Results";
    description.hidden = true;
    inputArea.hidden = true;
    results.replaceChildren(...content);
    results.hidden = false;
    notify("success", { image: "Top-5 retrieval results", video: "Top-3 retrieval results", summary: "Summary generated" }[module]);
  }

  async function start() {
    if (!selection || run.disabled) return;
    retireRun().catch(() => {});
    const chosen = selection;
    const job = { id: crypto.randomUUID(), controller: new AbortController(), timer: null };
    active = job;
    const options = { signal: job.controller.signal };
    const data = new FormData();
    data.set("module", module);
    if (chosen.sample) data.set("sample", "1");
    else data.set("upload", chosen.file);
    run.disabled = true;
    run.hidden = true;
    clear.title = "Cancel processing";
    clear.setAttribute("aria-label", clear.title);
    clear.focus({ preventScroll: true });
    notify("working", chosen.sample ? "Starting the sample run." : "Uploading " + chosen.name + "…");

    function finishControls() {
      clear.title = "Clear input and results";
      clear.setAttribute("aria-label", clear.title);
    }

    function showError(error) {
      if (active !== job || job.controller.signal.aborted) return;
      finishControls();
      run.disabled = false;
      run.hidden = false;
      notify("error", error instanceof TypeError ? "Could not reach the local server. Check that Flask is running." : error.message);
    }

    function update(payload) {
      if (active !== job) return;
      if (payload.state === "completed") {
        showResult(payload.result, job, chosen);
        finishControls();
      } else if (payload.state === "failed") {
        showError(new Error(payload.message));
      } else {
        notify("working", payload.message);
        job.timer = window.setTimeout(async () => {
          try { update(await jobRequest(job.id, options)); }
          catch (error) { showError(error); }
        }, 550);
      }
    }

    try {
      update(await jobRequest(job.id, { ...options, method: "POST", headers: requestHeader, body: data }));
    } catch (error) {
      showError(error);
    }
  }

  clear.addEventListener("click", () => reset(true));
  browse.addEventListener("click", () => input.click());
  sample.addEventListener("click", () => choose(null, true));
  input.addEventListener("change", () => {
    if (input.files.length) choose(input.files[0]);
  });
  run.addEventListener("click", start);
  drop.addEventListener("dragover", (event) => {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    drop.classList.add("is-dragging");
  });
  drop.addEventListener("dragleave", (event) => {
    if (!drop.contains(event.relatedTarget)) drop.classList.remove("is-dragging");
  });
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("is-dragging");
    const files = event.dataTransfer.files;
    if (files.length === 1) choose(files[0]);
    else if (files.length > 1) {
      notify("error", "Drop one file at a time.");
      clear.hidden = false;
    }
  });
  return () => retireRun().catch(() => {});
}

const clearRuns = panels.map(initializePanel);
document.addEventListener("dragover", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
document.addEventListener("drop", (event) => {
  if (event.dataTransfer.files.length) event.preventDefault();
});
window.addEventListener("pagehide", (event) => {
  if (!event.persisted) clearRuns.forEach((clear) => clear());
});
