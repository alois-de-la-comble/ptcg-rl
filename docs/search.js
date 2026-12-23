(function () {
  "use strict";
  const french = document.documentElement.lang === "fr";
  const INDEX = window.DOCS_INDEX;
  if (!INDEX) {  // search-index.js didn't load (a viewer that only shows this file): the lists below still work
    const input = document.getElementById("query");
    input.disabled = true;
    input.placeholder = french
      ? "Recherche indisponible. Consultez les listes ci-dessous."
      : "Search unavailable. Browse the lists below.";
    document.getElementById("hint").hidden = true;
    return;
  }
  const docsByFile = Object.fromEntries(INDEX.docs.map((doc) => [doc.file, doc]));

  function h(tag, attributes = {}, ...children) {
    const element = document.createElement(tag);
    for (const [key, value] of Object.entries(attributes)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") element.className = value;
      else if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
      else element.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      element.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return element;
  }

  // ------------------------------------------------------------------ search

  // Lower case without accents, one character for one, so that positions match the original text.
  function fold(text) {
    let out = "";
    for (const ch of text) {
      const folded = ch.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
      out += folded.length === ch.length ? folded : ch.length === 2 ? "  " : (folded[0] || " ");
    }
    return out;
  }

  const entries = INDEX.sections.map((section) => {
    const doc = docsByFile[section.doc];
    return {
      section, doc,
      heading: fold(section.heading), subheadings: section.subheadings.map(fold),
      title: fold(doc.title), text: fold(section.text),
    };
  });

  function occurrences(haystack, term) {
    let count = 0;
    for (let at = haystack.indexOf(term); at !== -1 && count < 6; at = haystack.indexOf(term, at + term.length)) count++;
    return count;
  }

  // Every word must appear in the section; headings weigh most, then the doc's title, then the text.
  function search(query) {
    const terms = fold(query).split(/\s+/).filter(Boolean);
    if (!terms.length) return [];
    const phrase = terms.join(" ");
    const results = [];
    for (const entry of entries) {
      let score = 0;
      let matched = true;
      for (const term of terms) {
        const inHeading = entry.heading.includes(term) ? 8 : 0;
        const inSub = entry.subheadings.some((sub) => sub.includes(term)) ? 4 : 0;
        const inTitle = entry.title.includes(term) ? 2 : 0;
        const inText = occurrences(entry.text, term);
        if (!inHeading && !inSub && !inTitle && !inText) { matched = false; break; }
        score += inHeading + inSub + inTitle + inText;
      }
      if (!matched) continue;
      if (terms.length > 1 && (entry.heading.includes(phrase) || entry.text.includes(phrase))) score += 6;
      results.push({ entry, score, terms });
    }
    return results.sort((a, b) => b.score - a.score);
  }

  // A piece of text around the first match, with the matches marked.
  function snippet(entry, terms) {
    const text = entry.section.text;
    const folded = entry.text;
    let first = terms.length > 1 ? folded.indexOf(terms.join(" ")) : -1;  // the whole phrase first
    if (first === -1) for (const term of terms) {
      const at = folded.indexOf(term);
      if (at !== -1 && (first === -1 || at < first)) first = at;
    }
    const start = first <= 60 ? 0 : text.lastIndexOf(" ", first - 60) + 1;
    const end = Math.min(text.length, start + 220);
    const piece = text.slice(start, end);
    const foldedPiece = folded.slice(start, end);
    const marks = [];
    for (const term of terms) {
      for (let at = foldedPiece.indexOf(term); at !== -1; at = foldedPiece.indexOf(term, at + term.length)) marks.push([at, at + term.length]);
    }
    marks.sort((a, b) => a[0] - b[0]);
    const nodes = [start > 0 ? "…" : ""];
    let cursor = 0;
    for (const [from, to] of marks) {
      if (from < cursor) continue;
      nodes.push(piece.slice(cursor, from), h("mark", {}, piece.slice(from, to)));
      cursor = to;
    }
    nodes.push(piece.slice(cursor), end < text.length ? "…" : "");
    return nodes;
  }

  const LIMIT = 30;
  let shown = [];
  let selected = 0;

  function renderResults(query) {
    const results = document.getElementById("results");
    const browse = document.getElementById("browse");
    const found = search(query);
    const active = query.trim() !== "";
    results.hidden = !active;
    browse.hidden = active;
    shown = found.slice(0, LIMIT);
    selected = 0;
    if (!active) return;
    if (!found.length) {
      const message = french
        ? "Aucun résultat. Essayez moins de mots ou des mots plus courts, ou effacez la recherche pour voir toute la documentation."
        : "No match. Try fewer or shorter words, or clear the search to browse every doc.";
      results.replaceChildren(h("p", { class: "count" }, message));
      return;
    }
    const count = found.length;
    const label = french ? "résultat" : "result";
    const total = `${count} ${label}${count > 1 ? "s" : ""}`;
    const limit = french ? `Les ${LIMIT} premiers sont affichés.` : `Showing the first ${LIMIT}.`;
    const hint = french ? "↑ ↓ pour naviguer, Entrée pour ouvrir." : "↑ ↓ to move, Enter to open.";
    results.replaceChildren(h("p", { class: "count" }, total, ". ", count > LIMIT ? limit + " " : "", h("span", {}, hint)),
      ...shown.map(({ entry, terms }, index) => {
        const sub = entry.section.subheadings.find((heading, i) => terms.some((term) => entry.subheadings[i].includes(term)));
        return h("a", { class: "result" + (index === 0 ? " selected" : ""), href: entry.section.url },
          h("div", { class: "where" }, `${entry.doc.icon} ${entry.doc.title}`),
          h("div", { class: "title" }, entry.section.heading, sub ? ` › ${sub}` : ""),
          h("div", { class: "snippet" }, snippet(entry, terms)));
      }));
  }

  function select(index) {
    const links = document.querySelectorAll("#results .result");
    if (!links.length) return;
    selected = (index + links.length) % links.length;
    links.forEach((link, i) => link.classList.toggle("selected", i === selected));
    links[selected].scrollIntoView({ block: "nearest" });
  }

  function setQuery(query) {
    const input = document.getElementById("query");
    input.value = query;
    renderResults(query);
    const url = new URL(location.href);
    if (query.trim()) url.searchParams.set("q", query); else url.searchParams.delete("q");
    history.replaceState(null, "", url);
  }

  function setup() {
    const input = document.getElementById("query");
    input.addEventListener("input", () => setQuery(input.value));
    input.addEventListener("keydown", (event) => {
      if (event.key === "ArrowDown") { event.preventDefault(); select(selected + 1); }
      else if (event.key === "ArrowUp") { event.preventDefault(); select(selected - 1); }
      else if (event.key === "Enter" && shown.length) { document.querySelectorAll("#results .result")[selected].click(); }
      else if (event.key === "Escape") { setQuery(""); }
    });
    document.querySelectorAll("#hint button").forEach((button) => button.addEventListener("click", () => { setQuery(button.textContent); input.focus(); }));
    document.addEventListener("keydown", (event) => {
      if (event.key === "/" && document.activeElement !== input) { event.preventDefault(); input.focus(); input.select(); }
    });
    const initial = new URL(location.href).searchParams.get("q");
    if (initial) setQuery(initial);
  }

  setup();
})();
