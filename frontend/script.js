(() => {
  "use strict";
  const API = (window.FLIXHUB_API_BASE || "").replace(/\/+$/, "");
  const $ = (id) => document.getElementById(id);
  const input = $("search"), list = $("suggestions"), status = $("status"), dialog = $("details");
  let suggestions = [], active = -1, debounce, searchSeq = 0, recSeq = 0, current = null;

  // All dataset and API text goes through textContent, never innerHTML.
  function el(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children.filter(Boolean));
    return node;
  }

  async function api(path, params) {
    const url = `${API}/api/${path}${params ? "?" + new URLSearchParams(params) : ""}`;
    let response;
    try {
      response = await fetch(url, { signal: AbortSignal.timeout(70000) });
    } catch {
      throw new Error("Cannot reach the FlixHub server. Check your connection and try again.");
    }
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
      const detail = data && typeof data.detail === "string" ? data.detail : null;
      const error = new Error(detail || `Request failed (${response.status}).`);
      error.suggestions = (data && data.suggestions) || [];
      throw error;
    }
    return data;
  }

  const meta = (item) => [item.type, item.release_year, item.rating, item.duration].filter(Boolean).join(" · ");

  function card(item) {
    const node = el("button", { type: "button", className: "card" },
      el("span", { className: "art" }, el("span", { className: "art-title", textContent: item.title })),
      el("span", { className: "body" },
        el("span", { className: "name", textContent: item.title }),
        el("span", { className: "meta", textContent: meta(item) }),
        el("span", { className: "genres", textContent: item.genres.join(", ") }),
        el("span", { className: "desc", textContent: item.description || "No description available." })));
    node.dataset.id = item.id;
    if (item.score !== undefined) {
      node.firstChild.append(el("span", { className: "badge", textContent: `Similarity ${item.score.toFixed(2)}`, title: "Cosine similarity, 0 to 1" }));
    }
    node.addEventListener("click", () => openDetails(item));
    return node;
  }

  function fill(container, items, emptyText) {
    container.replaceChildren(...(items.length ? items.map(card) : [el("p", { className: "empty", textContent: emptyText })]));
  }

  async function addPosters(items) {
    if (!items.length) return;
    try {
      const data = await api("posters", { ids: items.map((i) => i.id).join(",") });
      if (!data.enabled) return;
      $("tmdb-credit").hidden = false;
      for (const node of document.querySelectorAll(".card")) {
        const art = node.querySelector(".art"), poster = data.posters[node.dataset.id];
        if (!poster || art.querySelector("img")) continue;
        const img = el("img", { src: poster.poster_url, alt: "", loading: "lazy" });
        img.addEventListener("error", () => img.remove());
        art.insertBefore(img, art.querySelector(".badge"));
      }
    } catch { /* posters are optional */ }
  }

  function openDetails(item) {
    const rows = [["Genres", item.genres.join(", ")], ["Director", item.director], ["Cast", item.cast],
      ["Country", item.country], ["Added", item.date_added]].filter(([, v]) => v);
    const go = el("button", { type: "button", className: "btn", textContent: "More like this" });
    go.addEventListener("click", () => { dialog.close(); recommend({ id: item.id }); });
    const close = el("button", { type: "button", className: "chip", textContent: "Close" });
    close.addEventListener("click", () => dialog.close());
    dialog.replaceChildren(
      el("h2", { id: "details-title", textContent: item.title }),
      el("p", { className: "meta", textContent: meta(item) }),
      el("p", { textContent: item.description || "No description available." }),
      el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])),
      el("div", { className: "actions" }, go, close));
    dialog.showModal();
  }
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });

  function chips(label, entries) {
    return el("div", { className: "versions" }, el("span", { textContent: label }), ...entries.map(([text, action]) => {
      const chip = el("button", { type: "button", className: "chip", textContent: text });
      chip.addEventListener("click", action);
      return chip;
    }));
  }

  function showError(error) {
    const box = el("div", { className: "message", role: "alert" }, el("p", { textContent: error.message }));
    if (error.suggestions?.length) {
      box.append(chips("Did you mean:", error.suggestions.map((t) => [t, () => recommend({ title: t })])));
    }
    status.replaceChildren(box);
  }

  async function recommend(query) {
    const seq = ++recSeq;
    current = query;
    closeList();
    clearTimeout(debounce);
    searchSeq++;
    status.replaceChildren(el("div", { className: "loading" }, el("span", { className: "spinner" }), el("span", { textContent: "Finding similar titles…" })));
    $("results").hidden = false;
    $("selected").replaceChildren();
    for (const id of ["movies", "tv-shows"]) {
      $(id).replaceChildren(...Array.from({ length: 5 }, () => el("div", { className: "skeleton" })));
    }
    try {
      const data = await api("recommendations", { ...query, limit: $("limit").value, min_score: $("min-score").value });
      if (seq !== recSeq) return;
      const item = data.query;
      current = { id: item.id };
      input.value = item.title;
      status.replaceChildren();
      const panel = el("div", { className: "selected" },
        el("h2", { textContent: `Because you picked ${item.title}` }),
        el("p", { className: "meta", textContent: [meta(item), item.genres.join(", ")].filter(Boolean).join(" · ") }),
        el("p", { textContent: item.description || "" }));
      if (data.other_matches.length) {
        panel.append(chips("Same title, different release:", data.other_matches.map((o) =>
          [`${o.title} (${[o.type, o.release_year].filter(Boolean).join(", ")})`, () => recommend({ id: o.id })])));
      }
      $("selected").replaceChildren(panel);
      const empty = "Nothing above this similarity. Try lowering the minimum.";
      fill($("movies"), data.movies, empty);
      fill($("tv-shows"), data.tv_shows, empty);
      history.replaceState(null, "", `?id=${encodeURIComponent(item.id)}`);
      $("selected").scrollIntoView();
      addPosters([...data.movies, ...data.tv_shows]);
    } catch (error) {
      if (seq !== recSeq) return;
      $("results").hidden = true;
      showError(error);
    }
  }

  function closeList() {
    list.hidden = true;
    active = -1;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }

  function choose(item) { input.value = item.title; recommend({ id: item.id }); }

  function renderList() {
    list.replaceChildren(...suggestions.map((item, i) => {
      const li = el("li", { id: `option-${i}`, role: "option" },
        el("span", { textContent: item.title }),
        el("small", { textContent: [item.type, item.release_year].filter(Boolean).join(" · ") }));
      li.setAttribute("aria-selected", String(i === active));
      li.addEventListener("mousedown", (e) => { e.preventDefault(); choose(item); });
      return li;
    }));
    list.hidden = !suggestions.length;
    input.setAttribute("aria-expanded", String(!list.hidden));
    if (active >= 0) {
      input.setAttribute("aria-activedescendant", `option-${active}`);
      $(`option-${active}`).scrollIntoView({ block: "nearest" });
    }
  }

  input.addEventListener("input", () => {
    clearTimeout(debounce);
    const q = input.value.trim(), seq = ++searchSeq;
    if (!q) { suggestions = []; closeList(); return; }
    debounce = setTimeout(async () => {
      try {
        const data = await api("search", { q });
        if (seq !== searchSeq) return;
        suggestions = data.results;
        active = -1;
        renderList();
      } catch { closeList(); }
    }, 220);
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { if (!list.hidden) e.preventDefault(); closeList(); return; }
    if (list.hidden) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const step = e.key === "ArrowDown" ? 1 : -1;
      active = active < 0 ? (step > 0 ? 0 : suggestions.length - 1) : (active + step + suggestions.length) % suggestions.length;
      renderList();
    } else if (e.key === "Enter" && active >= 0) {
      e.preventDefault();
      choose(suggestions[active]);
    }
  });
  input.addEventListener("blur", closeList);

  $("search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const title = input.value.trim();
    if (title) recommend({ title });
    else showError(new Error("Type a movie or TV show title first."));
  });
  $("min-score").addEventListener("input", (e) => { $("score-out").value = Number(e.target.value).toFixed(2); });
  for (const id of ["limit", "min-score"]) {
    $(id).addEventListener("change", () => { if (current && !$("results").hidden) recommend(current); });
  }
  $("home-link").addEventListener("click", (e) => {
    e.preventDefault();
    recSeq++;
    current = null;
    input.value = "";
    status.replaceChildren();
    $("results").hidden = true;
    history.replaceState(null, "", location.pathname);
    window.scrollTo(0, 0);
  });

  async function loadRecent() {
    for (const id of ["recent-movies", "recent-tv"]) {
      $(id).replaceChildren(...Array.from({ length: 5 }, () => el("div", { className: "skeleton" })));
    }
    try {
      const data = await api("recent", { limit: 10 });
      fill($("recent-movies"), data.movies, "No dated titles in this catalogue.");
      fill($("recent-tv"), data.tv_shows, "No dated titles in this catalogue.");
      addPosters([...data.movies, ...data.tv_shows]);
    } catch (error) {
      $("recent").hidden = true;
      $("nav-recent").hidden = true;
      showError(error);
    }
  }

  loadRecent();
  const startId = new URLSearchParams(location.search).get("id");
  if (startId) recommend({ id: startId });
})();
