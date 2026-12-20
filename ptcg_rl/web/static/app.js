"use strict";

// What the page knows besides the server's view.
const page = {
  view: null,
  cards: {},          // card name -> {image, small, supertype, type, provides}
  filter: null,       // {card, position, attack}: narrows the options after a click on the board
  reveal: readSetting("reveal", false),
  showChoices: readSetting("showChoices", true),
  logMark: null,      // log length before the human's last move: later lines are highlighted
  busy: false,
  gameOverShown: false,
  replayPause: readSetting("replayPause", 2000),  // ms between two of the opponent's moves; 0 shows them at once
  replaying: null,    // the move being replayed: {event}, while the opponent's moves are shown one by one
  skip: false,        // the user asked to see the end of the replay now
  paused: false,      // the user paused the replay: it waits at the end of the current pause
  holding: false,     // the replay is waiting for the user to resume
  wake: null,         // ends the current wait early
  damage: null,       // Pokémon uid -> damage on the board drawn last, to animate what changed
  refreshAfter: false,
};

const HAND_KINDS = new Set(["play_basic", "evolve", "attach", "play_trainer", "card"]);
const KIND_GROUPS = [
  ["play_basic", "Bench a Basic"], ["evolve", "Evolve"], ["attach", "Attach"], ["play_trainer", "Play a Trainer"],
  ["use_power", "Use a Poké-Power"], ["retreat", "Retreat"], ["attack", "Attack"], ["end_turn", null],
];
const CONDITION_LABELS = { asleep: "Asleep", paralyzed: "Paralyzed", confused: "Confused" };

function readSetting(name, fallback) {
  try {
    const stored = localStorage.getItem("ptcg." + name);
    return stored === null ? fallback : JSON.parse(stored);
  } catch { return fallback; }
}
function writeSetting(name, value) {
  try { localStorage.setItem("ptcg." + name, JSON.stringify(value)); } catch { /* private mode */ }
}

// ------------------------------------------------------------------ server

async function api(path, body) {
  const request = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, reveal: page.reveal }) };
  const response = await fetch(path, request);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

async function act(path, body = {}, { markLog = false } = {}) {
  if (page.busy) return;
  page.busy = true;
  try {
    const before = page.view ? page.view.log.length : 0;
    const view = await api(path, body);
    page.logMark = markLog ? before : null;
    page.filter = null;
    const sameGame = path === "/api/play";
    if (!sameGame) {
      page.gameOverShown = false;
      page.damage = null;  // another game, or rewound: nothing to animate
      closeModal();
    }
    if (view.warning && (await askOak(view.warning)) === "undo") {
      page.logMark = null;
      page.damage = null;
      render(await api("/api/undo", {}));
      return;
    }
    await replay(view);
    render(view, { animate: sameGame || view.replay?.length > 0 });
  } catch (error) {
    toast(error.message);
  } finally {
    page.busy = false;
    if (page.refreshAfter) {
      page.refreshAfter = false;
      refresh();
    }
  }
}

async function refresh() {
  render(await api(`/api/state?reveal=${page.reveal ? 1 : 0}`));
}

// ------------------------------------------------------------------ Professor Oak

function percent(probability) {
  return probability < 0.01 ? "under 1%" : `${Math.round(100 * probability)}%`;
}

// The trained opponent thinks the human's last move is a blunder: Professor Oak says so before the
// opponent replies. Resolves "undo" (back to that decision) or "dismiss" (go on).
function askOak(warning) {
  return oakDialog([
    h("strong", {}, "Hold on! Are you sure?"),
    warning.prompt ? h("p", { class: "oak-prompt" }, warning.prompt) : null,
    h("p", {}, "You chose ", h("b", {}, warning.chosen), `. The model gives that move ${percent(warning.chosen_probability)}.`),
    h("p", {}, "It would have played ", h("b", {}, warning.best), ` (${percent(warning.best_probability)}).`),
  ], "Undo", "Dismiss").then(action => action === "primary" ? "undo" : "dismiss");
}

function oakDialog(message, primary, secondary) {
  return new Promise((resolve) => {
    const done = (answer) => {
      document.removeEventListener("keydown", onKey, true);
      overlay.remove();
      resolve(answer);
    };
    const onKey = (event) => {
      if (event.key === "Escape" || (event.key === "u" && primary === "Undo")) {
        event.preventDefault();
        event.stopPropagation();
        done(event.key === "Escape" ? "dismiss" : "primary");
      }
    };
    const button = h("button", { class: "primary", onclick: () => done("primary") }, primary);
    const overlay = h("div", { class: "oak", role: "alertdialog", "aria-label": "Professor Oak" },
      h("img", { src: "oak.png", alt: "Professor Oak" }),
      h("div", { class: "oak-bubble" }, message,
        h("div", { class: "row" },
          h("button", { onclick: () => done("dismiss"), title: "Esc" }, secondary),
          button)));
    document.addEventListener("keydown", onKey, true);
    document.body.append(overlay);
    button.focus();
  });
}

// ------------------------------------------------------------------ the opponent's moves, one by one

// Waits `ms` (Infinity: until woken). Skip and resume wake it.
function sleep(ms) {
  return new Promise((resolve) => {
    const timer = Number.isFinite(ms) ? setTimeout(resolve, ms) : null;
    page.wake = () => { clearTimeout(timer); resolve(); };
  });
}

async function pause(ms) {
  await sleep(ms);
  while (page.paused && !page.skip) {
    page.holding = true;
    await sleep(Infinity);
    page.holding = false;
  }
}

function skipReplay() {
  page.skip = true;
  page.wake?.();
}

function togglePause() {
  page.paused = !page.paused;
  if (!page.paused && page.holding) page.wake?.();
  renderDecision();
}

// Draws the board after each move of `view.replay` with a pause between them, the last move
// included (it is often a choice that follows an attack), unless it only ends the turn or is the
// human's own: then the caller's final view shows it. The human's own move gets a short pause, and
// no spotlight or picked cards: the human just made it.
async function replay(view) {
  const frames = view.replay || [];
  if (!frames.length || !page.replayPause) return;
  page.skip = false;
  try {
    for (const [index, frame] of frames.entries()) {
      if (page.skip) break;
      const event = frame.event;
      const mine = event.player === view.human;
      if (index === frames.length - 1 && (event.kind === "end_turn" || mine)) break;
      if (mine || !event.selection) hideSelection();
      page.replaying = frame;
      if (!mine && event.highlight) {
        renderDecision();
        await spotlight(event);
        if (page.skip) break;
      }
      // A chosen Pokémon gets its check mark before the move too: the move may take it away (Super Scoop Up).
      const chosen = event.kind === "target" && !mine ? checkPokemon(`[data-position="${positionKey(event.target)}"]`) : null;
      if (chosen) {
        renderDecision();
        await pause(page.replayPause * 0.4);
        if (page.skip) break;
      }
      render({
        ...view, ...frame.board, decision: null, can_undo: false,
        log: view.log.slice(0, frame.board.log_length), trail: view.trail.slice(0, frame.board.trail_length),
      }, { animate: true });
      if (chosen) checkPokemon(`[data-uid="${chosen}"]`);
      if (event.selection && !mine) showSelection(event.selection, event.kind === "card");
      await pause(mine ? page.replayPause / 2 : page.replayPause);
    }
  } finally {
    clearSpotlight();
    hideSelection();
    page.replaying = null;
    page.paused = page.holding = false;
    page.wake = null;
  }
}

// The part of the board on screen: overlays go in its middle.
function boardOnScreen() {
  const board = document.getElementById("board").getBoundingClientRect();
  const top = Math.max(board.top, 0);
  const bottom = Math.min(board.bottom, window.innerHeight);
  return { left: board.left, width: board.width, top, bottom, height: bottom - top };
}

function centerOnBoard(element) {
  const area = boardOnScreen();
  element.style.left = `${area.left + area.width / 2 - element.offsetWidth / 2}px`;
  element.style.top = `${Math.max(8, area.top + area.height / 2 - element.offsetHeight / 2)}px`;
}

const SELECTION_TITLES = { search: "Search", choose_card: "Choice", discard: "Discard", discard_energy: "Discard" };

// The cards an effect picked so far, big in the middle of the board, each with a check mark; once
// it is done (the last card it may pick, or it stopped), a "Done" stamp.
function showSelection(selection, added) {
  hideSelection();
  const { cards, done } = selection;
  const area = boardOnScreen();
  const width = Math.max(90, Math.min(cards.length > 2 ? 140 : 180, ((area.height - 120) * 63) / 88));
  const status = done ? (cards.length ? "✓ Done" : "✓ Done · nothing chosen") : "Choosing…";
  const who = selection.player === page.view.human ? "You" : playerLabel(selection.player);
  const element = h("div", { class: `selection ${done ? "done" : ""}` },
    h("div", { class: "selection-cards" }, cards.map((name, index) => {
      const info = page.cards[name];
      return h("div", { class: `selection-card ${added && index === cards.length - 1 ? "new" : ""}`, style: `width:${width}px` },
        info ? h("img", { src: info.image, alt: name }) : h("div", { class: "card" }, h("span", { class: "fallback" }, name)),
        h("span", { class: "check" }, "✓"));
    })),
    h("div", { class: "caption" },
      h("small", {}, [who, selection.source, SELECTION_TITLES[selection.kind]].filter(Boolean).join(" · ")),
      h("strong", {}, status)));
  document.getElementById("effects").append(element);
  centerOnBoard(element);
}

function hideSelection() {
  document.querySelector("#effects .selection")?.remove();
}

// A check mark on the Pokémon of the board matching `selector`, until the board is drawn again.
// Returns that Pokémon's uid, or null when it is not on the board.
function checkPokemon(selector) {
  const slot = document.querySelector(`.slot${selector}`);
  if (!slot) return null;
  slot.querySelector(".card").append(h("span", { class: "check target-check" }, "✓"));
  return slot.dataset.uid;
}

function eventText(event) {
  if (event.decision === "main" || !event.prompt) return event.label;
  return `${event.prompt.replace(/[.:?]\s*$/, "")}: ${event.label}`;
}

// Shows a move big before its result: the Pokémon that attacks or uses a Poké-Power, with the name
// next to it, or the Supporter card in the middle of the board.
async function spotlight(event) {
  const layer = document.getElementById("effects");
  const slot = event.actor && document.querySelector(`.slot[data-position="${positionKey(event.actor)}"]`);
  const kind = { attack: "Attack", power: "Poké-Power", supporter: "Supporter" }[event.highlight];
  if (slot) {
    slot.classList.add("spotlight");
    const rect = slot.querySelector(".card").getBoundingClientRect();
    const callout = h("div", { class: `callout ${event.highlight}` }, h("small", {}, kind), h("strong", {}, event.title));
    layer.append(callout);
    const toRight = rect.right + rect.width * 0.35 + 220 < window.innerWidth;
    callout.style.top = `${rect.top + rect.height / 2 - callout.offsetHeight / 2}px`;
    callout.style.left = toRight ? `${rect.right + rect.width * 0.3 + 12}px` : `${rect.left - rect.width * 0.3 - callout.offsetWidth - 12}px`;
  } else if (event.card) {
    const info = page.cards[event.card];
    const shown = h("div", { class: `played-card ${event.highlight}` },
      info ? h("img", { src: info.image, alt: event.card }) : h("div", { class: "card" }, h("span", { class: "fallback" }, event.card)),
      h("div", { class: "caption" }, h("small", {}, `${playerLabel(event.player)} · ${kind}`), h("strong", {}, event.title)));
    // In the middle of the part of the board on screen, small enough to fit in it.
    shown.style.width = `${Math.max(120, Math.min(220, ((boardOnScreen().height - 90) * 63) / 88))}px`;
    layer.append(shown);
    centerOnBoard(shown);
  }
  await pause(page.replayPause * 0.75);
  clearSpotlight();
}

function clearSpotlight() {
  for (const element of document.querySelectorAll(".spotlight")) element.classList.remove("spotlight");
  for (const element of document.querySelectorAll("#effects .callout, #effects .played-card")) element.remove();
}

function damageByPokemon(view) {
  const damage = new Map();
  for (const side of view.players) {
    for (const slot of [side.active, ...side.bench]) if (slot) damage.set(slot.uid, slot.damage);
  }
  return damage;
}

// Where each Pokémon on the board is drawn, before the board is drawn again: a Pokémon Knocked Out
// is no longer on the new board, so its animation starts from here.
function pokemonOnScreen() {
  const shown = new Map();
  for (const element of document.querySelectorAll(".slot[data-uid]")) {
    const card = element.querySelector(".card");
    shown.set(Number(element.dataset.uid), { name: card.dataset.name, rect: card.getBoundingClientRect() });
  }
  return shown;
}

// The Pokémon Knocked Out since the board drawn last (the game lists them by uid), where they stood.
function animateKnockOuts(shown, knockedOutBefore, knockedOut) {
  for (const uid of knockedOut) {
    if (!knockedOutBefore.has(uid) && shown.has(uid)) knockOut(shown.get(uid));
  }
}

// The card shakes and flashes red where it stood, then falls away, under a "Knocked Out!" label.
function knockOut({ name, rect }) {
  const layer = document.getElementById("effects");
  const info = page.cards[name];
  const ghost = h("div", { class: "ko-ghost" }, info ? h("img", { src: info.small, alt: "" }) : h("span", { class: "fallback" }, name));
  Object.assign(ghost.style, { left: `${rect.left}px`, top: `${rect.top}px`, width: `${rect.width}px`, height: `${rect.height}px` });
  const label = h("div", { class: "ko-label" }, "Knocked Out!");
  Object.assign(label.style, { left: `${rect.left + rect.width / 2}px`, top: `${rect.top + rect.height / 2}px` });
  ghost.addEventListener("animationend", () => ghost.remove());
  label.addEventListener("animationend", () => label.remove());
  layer.append(ghost, label);
}

// Damage that appears grows out of the Pokémon; damage that moves (a loss and a gain of the same
// size in one move) flies from one Pokémon to the other; healed damage floats away in green.
function animateDamage(before, after) {
  const changes = [];
  for (const [uid, damage] of after) {
    if (before.has(uid) && before.get(uid) !== damage) changes.push({ uid, delta: damage - before.get(uid) });
  }
  for (const loss of changes.filter((change) => change.delta < 0)) {
    const gain = changes.find((change) => change.delta === -loss.delta && !change.paired);
    if (!gain) continue;
    loss.paired = gain.paired = true;
    flyDamage(loss.uid, gain.uid, gain.delta);
  }
  for (const change of changes) {
    if (!change.paired) popDamage(change.uid, change.delta);
    if (change.delta > 0) document.querySelector(`.slot[data-uid="${change.uid}"] .damage`)?.classList.add("bump");
  }
}

function slotCenter(uid) {
  const card = document.querySelector(`.slot[data-uid="${uid}"] .card`);
  if (!card) return null;
  const rect = card.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

function popDamage(uid, delta) {
  const center = slotCenter(uid);
  if (!center) return;
  const element = h("div", { class: `damage-pop ${delta > 0 ? "hit" : "heal"}` }, delta > 0 ? `-${delta}` : `+${-delta}`);
  element.style.left = `${center.x}px`;
  element.style.top = `${center.y}px`;
  element.addEventListener("animationend", () => element.remove());
  document.getElementById("effects").append(element);
}

function flyDamage(fromUid, toUid, amount) {
  const from = slotCenter(fromUid);
  const to = slotCenter(toUid);
  if (!from || !to) return popDamage(toUid, amount);
  const element = h("div", { class: "damage-fly" }, amount);
  element.style.left = `${from.x}px`;
  element.style.top = `${from.y}px`;
  document.getElementById("effects").append(element);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    element.style.transform = `translate(calc(-50% + ${to.x - from.x}px), calc(-50% + ${to.y - from.y}px)) scale(1.3)`;
  }));
  element.addEventListener("transitionend", () => { element.remove(); popDamage(toUid, amount); }, { once: true });
}

function choose(option) {
  if (puzzles.current !== null) return puzzles.answer(option.index);
  act("/api/play", { index: option.index, steps: page.view.steps }, { markLog: true });
}

// ------------------------------------------------------------------ small DOM helpers

function h(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") element.className = value;
    else if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
    else if (key === "dataset") Object.assign(element.dataset, value);
    else element.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return element;
}

function playerLabel(index) {
  return page.view.players[index].label;
}

function withNames(line) {
  const human = `P${page.view.human}`;
  return line.replace(new RegExp(`\\b${human}\\b`, "g"), `${human} (you)`);
}

function positionKey(position) {
  return position ? `${position[0]},${position[1]}` : null;
}

function toast(message) {
  const element = document.getElementById("toast");
  element.textContent = message;
  element.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { element.hidden = true; }, 3500);
}

// ------------------------------------------------------------------ cards

function cardFace(name, { size = "", extraClass = "" } = {}) {
  const info = page.cards[name];
  const element = h("div", { class: `card ${size} ${extraClass}`, dataset: { name }, title: name });
  if (info) {
    const image = h("img", { src: info.small, alt: name, loading: "lazy" });
    image.addEventListener("error", () => { image.remove(); element.append(h("span", { class: "fallback" }, name)); });
    element.append(image);
  } else {
    element.append(h("span", { class: "fallback" }, name));
  }
  return element;
}

function cardBack(size = "") {
  return h("div", { class: `card card-back ${size}`, "aria-label": "face-down card" });
}

function energyPip(name) {
  const info = page.cards[name] || {};
  if (name === "PlusPower") return h("span", { class: "energy C", title: name }, "+10");
  if (name === "Boost Energy") return h("span", { class: "energy C", title: name }, "3");
  if (name === "React Energy") return h("span", { class: "energy C", title: name }, "R");
  if (name === "Multi Energy" || name === "Rainbow Energy") return h("span", { class: "energy multi", title: name }, "★");
  if (name === "Holon's Castform") return h("span", { class: "energy castform", title: name + " (2 of any type)" }, "2");
  if (name === "Holon's Voltorb") return h("span", { class: "energy C", title: name + " (Colorless)" }, "C");
  const code = info.provides || "C";
  return h("span", { class: `energy ${code}`, title: name }, code);
}

// ------------------------------------------------------------------ options and the board

function decision() {
  return page.view.decision;
}

function optionsForHandCard(name) {
  const current = decision();
  if (!current) return [];
  return current.options.filter((option) => option.card === name && HAND_KINDS.has(option.kind));
}

function optionsForPosition(position) {
  const current = decision();
  if (!current) return [];
  const key = positionKey(position);
  const byTarget = current.options.filter((option) => positionKey(option.target) === key);
  if (byTarget.length || position[1] !== 0 || position[0] !== page.view.human) return byTarget;
  return current.options.filter((option) => option.kind === "attack");  // the human's Active: its attacks
}

function visibleOptions() {
  const current = decision();
  if (!current) return [];
  const filter = page.filter;
  if (!filter) return current.options;
  return current.options.filter((option) =>
    (filter.card === undefined || (option.card === filter.card && HAND_KINDS.has(option.kind))) &&
    (filter.position === undefined || optionsForPosition(filter.position).includes(option)));
}

function clickHandCard(name) {
  const matches = page.filter?.position ? visibleOptions().filter((option) => option.card === name) : optionsForHandCard(name);
  if (!matches.length) return;
  if (matches.length === 1 && decision().kind === "main") return choose(matches[0]);
  page.filter = { card: name };
  render(page.view);
}

function clickSlot(position) {
  let matches = optionsForPosition(position);
  if (page.filter?.card !== undefined) matches = matches.filter((option) => option.card === page.filter.card && HAND_KINDS.has(option.kind));
  if (!matches.length) return;
  if (matches.length === 1 && matches[0].target) return choose(matches[0]);
  page.filter = page.filter?.card !== undefined ? { ...page.filter, position } : { position };
  render(page.view);
}

function highlightOption(option, on) {
  for (const element of document.querySelectorAll(".hovered")) element.classList.remove("hovered");
  if (!on || !option) return;
  if (option.card && HAND_KINDS.has(option.kind)) {
    for (const element of document.querySelectorAll(`.hand .card[data-name="${CSS.escape(option.card)}"]`)) element.classList.add("hovered");
  }
  const key = option.kind === "attack" ? positionKey([page.view.human, 0]) : positionKey(option.target);
  if (key) document.querySelector(`.slot[data-position="${key}"] .card`)?.classList.add("hovered");
}

// ------------------------------------------------------------------ rendering

function render(view, { animate = false } = {}) {
  const shown = animate && page.damage ? pokemonOnScreen() : null;
  const knockedOutBefore = new Set(page.view?.knocked_out || []);
  page.view = view;
  renderStatus();
  renderBoard();
  renderDecision();
  renderLog();
  const damage = damageByPokemon(view);
  if (shown) {
    animateDamage(page.damage, damage);
    animateKnockOuts(shown, knockedOutBefore, view.knocked_out || []);
  }
  page.damage = damage;
  document.getElementById("undo").disabled = !view.can_undo;
  document.getElementById("reveal").checked = page.reveal;
  document.getElementById("show-choices").checked = page.showChoices;
  // Once the replay is over, and after the last Knock Out or damage has played.
  if (view.phase === "over" && !page.gameOverShown && !page.replaying) {
    page.gameOverShown = true;
    const playing = document.querySelector("#effects > *");
    setTimeout(() => { if (page.view?.phase === "over") showGameOver(); }, playing ? 1900 : 0);
  }
}

function renderStatus() {
  const view = page.view;
  const status = view.phase === "over" ? `<b>game over</b> after ${view.turn} turns` : "";
  document.getElementById("status").innerHTML = status;
  const [deck, agentDeck] = [view.deck || "absolutions", view.agent_deck || "absolutions"];  // an older server sends neither
  document.title = deck === agentDeck ? `${deckLabel(deck)} mirror` : `${deckLabel(deck)} vs ${deckLabel(agentDeck)}`;
}

function renderBoard() {
  const view = page.view;
  const board = document.getElementById("board");
  const opponent = 1 - view.human;
  board.replaceChildren(renderSide(view.players[opponent], true), renderCenter(), renderSide(view.players[view.human], false));
}

function renderSide(side, isTop) {
  const view = page.view;
  const mine = side.index === view.human;
  const head = h("div", { class: "side-head" },
    h("span", { class: "name" }, `${side.label} (P${side.index})`),
    view.phase === "play" && view.current === side.index ? h("span", { class: "turn-marker" }, "to play") : null,
    isTop && view.phase === "setup" ? h("span", { class: "phase-marker", title: "Both players choose their Active and Benched Pokémon" }, "setup") : null,
    isTop && view.phase === "play" ? h("span", { class: "phase-marker", title: "Turns of both players, counted together" }, `turn ${view.turn}`) : null,
    view.phase !== "setup" ? [
      chip("Energy", side.flags.energy_attached), chip("Supporter", side.flags.supporter_played),
      chip("Stadium", side.flags.stadium_played), chip("Retreat", side.flags.retreated),
    ] : null,
    side.deck_top?.length ? h("span", {}, "Next draw · ", side.deck_top[0]) : null,
    side.supporter_zone.length ? h("span", {}, "Supporter: ", side.supporter_zone.join(", ")) : null,
  );

  const prizes = h("div", { class: "prizes", title: `${side.prizes.length} prize(s) left` },
    side.prizes.map((name) => (name ? cardFace(name, { size: "small" }) : cardBack("small"))));
  const piles = h("div", { class: "piles" },
    pile("Deck", side.deck_count, side.deck, side.deck ? `${side.label}'s deck, top card first` : null, true),
    pile("Discard", side.discard.length, side.discard, `${side.label}'s discard pile`, false));

  let active;
  if (side.face_down_count) active = h("div", { class: "slot active" }, cardBack(), h("span", { class: "hp" }, `${side.face_down_count} face down`));
  else active = side.active ? slotElement(side.active, true) : h("div", { class: "bench-slot-empty" });
  const benchSlots = side.bench.map((slot) => slotElement(slot, false));
  for (let index = side.bench.length; index < view.bench_limit; index += 1) benchSlots.push(h("div", { class: "bench-slot-empty" }));
  const bench = h("div", { class: "bench", title: "Bench" }, benchSlots);
  const fieldRow = h("div", { class: "field-row" }, prizes, h("div", { class: "active-zone" }, active), bench, piles);

  // A hidden hand is only a count; a visible one is a row of cards.
  const hand = side.hand
    ? h("div", { class: "hand" }, side.hand.map((name) => (mine ? handCard(name, true) : cardFace(name, { size: "small" }))))
    : null;
  head.append(h("span", { class: "hand-count" }, `Hand ${side.hand_count}`));

  const rows = isTop ? [head, hand, fieldRow] : [fieldRow, hand, head];
  return h("div", { class: `side ${isTop ? "top" : "bottom"}` }, rows);
}

function chip(label, on) {
  return h("span", { class: `chip ${on ? "on" : ""}`, title: on ? `${label}: done this turn` : `${label}: not yet this turn` }, label);
}

function pile(label, count, cards, title, faceDown) {
  let top;
  if (!count) top = h("div", { class: "pile-empty" });
  else if (faceDown) top = cardBack();
  else top = cardFace(cards[cards.length - 1]);
  const button = h("button", { class: "pile", title: cards ? "Click to see the cards" : label },
    top, h("span", { class: "count" }, `${label} ${count}`));
  if (cards && count) button.addEventListener("click", () => showCardList(title, faceDown ? cards : [...cards].reverse()));
  return button;
}

function handCard(name, mine) {
  const element = cardFace(name);
  if (mine && optionsForHandCard(name).length) {
    element.classList.add("playable");
    element.addEventListener("click", () => clickHandCard(name));
  }
  if (page.filter?.card !== undefined && page.filter.card !== name) element.classList.add("dimmed");
  return element;
}

function slotElement(slot, isActive) {
  const conditionClass = slot.condition ? `rot-${slot.condition}` : "";
  const card = cardFace(slot.name, { extraClass: conditionClass });
  if (slot.stack.length > 1) card.append(h("span", { class: "stack-badge", title: slot.stack.join(" → ") }, `+${slot.stack.length - 1}`));
  if (slot.damage) card.append(h("span", { class: "damage" }, slot.damage));
  const left = slot.hp - slot.damage;
  const bar = h("div", { class: "hp-bar" }, h("span", { class: left <= slot.hp / 3 ? "low" : "", style: `width:${Math.max(0, (100 * left) / slot.hp)}%` }));
  const markers = h("div", { class: "markers" },
    slot.condition ? h("span", { class: "marker condition" }, CONDITION_LABELS[slot.condition]) : null,
    slot.poisoned ? h("span", { class: "marker poisoned" }, "Poisoned") : null,
    slot.burned ? h("span", { class: "marker burned" }, "Burned") : null,
    slot.power_used ? h("span", { class: "marker condition" }, "Power used") : null,
    slot.no_attack ? h("span", { class: "marker condition" }, "No attack") : null,
    slot.no_retreat ? h("span", { class: "marker condition" }, "No retreat") : null,
    slot.protected ? h("span", { class: "marker protected", title: "Effects of attacks are prevented" }, "Protected") : null);
  const element = h("div", { class: `slot ${isActive ? "active" : ""}`, dataset: { position: positionKey(slot.position), uid: slot.uid } },
    card,
    h("div", { style: "width:100%" }, bar),
    h("span", { class: "hp" }, `${left}/${slot.hp} HP`),
    h("span", { class: "retreat" }, `retreat ${slot.retreat}`),
    h("div", { class: "energies" }, [...slot.energies, ...(slot.attached || [])].map(energyPip)),
    markers);
  const matches = optionsForPosition(slot.position);
  if (matches.length) {
    card.classList.add("targetable");
    card.addEventListener("click", () => clickSlot(slot.position));
  }
  if (page.filter?.position && positionKey(page.filter.position) !== positionKey(slot.position)) card.classList.add("dimmed");
  return element;
}

function renderCenter() {
  const view = page.view;
  return h("div", { class: "center-strip" },
    h("span", { class: "label" }, "Stadium"),
    view.stadium ? [cardFace(view.stadium.name, { size: "small" }), h("span", {}, `${view.stadium.name} (${playerLabel(view.stadium.owner)})`)] : h("span", { class: "label" }, "none"),
    view.limbo.length ? [h("span", { class: "label" }, "· Being played"), view.limbo.map((name) => cardFace(name, { size: "small" }))] : null,
  );
}

function renderDecision() {
  const view = page.view;
  const box = document.getElementById("decision");
  const current = decision();
  if (page.replaying) {
    const event = page.replaying.event;
    const who = event.player === view.human ? "You" : playerLabel(event.player);
    box.replaceChildren(h("h2", {}, `${who} · turn ${view.turn}${page.paused ? " · paused" : ""}`),
      h("p", { class: "prompt replay-move" }, eventText(event)),
      h("div", { class: "row" },
        h("button", { onclick: togglePause, title: "Pause or resume the opponent's moves (Space)" }, page.paused ? "Resume ▶" : "Pause ❚❚"),
        h("button", { onclick: skipReplay, title: "Show the end of the turn now (Esc)" }, "Skip ▸▸")));
    return;
  }
  if (!current) {
    const text = view.phase === "over" ? gameOverText() : "Waiting…";
    box.replaceChildren(h("h2", {}, "Decision"), h("p", { class: "waiting" }, text),
      view.phase === "over" ? h("button", { onclick: () => newGame() }, "New game") : null);
    return;
  }
  const options = visibleOptions();
  const title = puzzles.current === null ? "Your decision" : `Puzzle ${puzzles.current + 1} · Choose the best move`;
  const children = [h("h2", {}, title), h("p", { class: "prompt" }, current.prompt || current.kind)];
  if (page.filter) {
    const what = page.filter.card ?? (page.filter.position ? "this Pokémon" : "");
    children.push(h("div", { class: "filter-note" }, `Options for ${what}`,
      h("button", { onclick: () => { page.filter = null; render(page.view); } }, "Show all")));
  }
  let shortcut = 0;
  const optionButton = (option) => {
    shortcut += 1;
    const button = h("button", {
      class: `option ${option.kind === "end_turn" ? "end" : ""} ${option.kind === "attack" ? "attack" : ""}`,
      dataset: { shortcut },
      onclick: () => choose(option),
      onmouseenter: () => highlightOption(option, true),
      onmouseleave: () => highlightOption(option, false),
    },
    shortcut <= 9 ? h("span", { class: "key" }, shortcut) : h("span", { class: "key" }),
    option.card && page.cards[option.card] && option.kind !== "attack" ? cardFace(option.card, { size: "tiny" }) : null,
    h("span", {}, option.label));
    return button;
  };
  if (current.kind === "main" && !page.filter) {
    for (const [kind, title] of KIND_GROUPS) {
      const group = options.filter((option) => option.kind === kind);
      if (!group.length) continue;
      children.push(h("div", { class: "option-group" }, title ? h("h3", {}, title) : null, h("div", { class: "options" }, group.map(optionButton))));
    }
    const other = options.filter((option) => !KIND_GROUPS.some(([kind]) => kind === option.kind));
    if (other.length) children.push(h("div", { class: "options" }, other.map(optionButton)));
  } else {
    children.push(h("div", { class: "options" }, options.map(optionButton)));
  }
  box.replaceChildren(...children);
}

function renderLog() {
  const view = page.view;
  const list = document.getElementById("log");
  const items = [];
  const choicesAt = new Map();
  if (page.showChoices) {
    for (const entry of view.trail) {
      if (!choicesAt.has(entry.log_index)) choicesAt.set(entry.log_index, []);
      choicesAt.get(entry.log_index).push(entry);
    }
  }
  const choiceItems = (index) => (choicesAt.get(index) || []).map((entry) =>
    h("li", { class: "choice", title: entry.prompt }, `› P${entry.player} chose: ${entry.label}`));
  view.log.forEach((line, index) => {
    items.push(...choiceItems(index));
    const isNew = page.logMark !== null && index >= page.logMark;
    items.push(h("li", { class: `${line.startsWith("---") ? "turn" : ""} ${isNew ? "new" : ""}` }, withNames(line)));
  });
  items.push(...choiceItems(view.log.length));
  list.replaceChildren(...items);
  list.scrollTop = list.scrollHeight;
}

function gameOverText() {
  const view = page.view;
  if (view.winner === null) return `Draw (${view.end_reason}).`;
  return `${view.winner === view.human ? "You win" : `${playerLabel(view.winner)} wins`} (${view.end_reason}).`;
}

// ------------------------------------------------------------------ modals

function openModal(title, ...content) {
  document.getElementById("modal-title").textContent = title;
  document.getElementById("modal-body").replaceChildren(...content);
  document.getElementById("modal").hidden = false;
}

function closeModal() {
  document.getElementById("modal").hidden = true;
}

function showCardList(title, cards) {
  openModal(`${title} (${cards.length})`, h("div", { class: "card-list" }, cards.map((name) => cardFace(name))));
}

function showGameOver() {
  const view = page.view;
  const headline = view.winner === null ? "Draw" : view.winner === view.human ? "You win!" : `${playerLabel(view.winner)} wins`;
  openModal("Game over",
    h("div", { class: "game-over" }, h("strong", {}, headline), `${view.end_reason} · turn ${view.turn}`),
    h("div", { class: "row" }, h("button", { onclick: closeModal }, "Look at the board"), h("button", { onclick: () => { closeModal(); newGame(); } }, "New game")));
}

async function showExport() {
  const exported = await api("/api/export");
  const json = JSON.stringify({
    seed: exported.seed, human: exported.human, agent: exported.agent, deck: exported.deck, agent_deck: exported.agent_deck, history: exported.history,
  });
  const copyButton = (text) => h("button", {
    onclick: async () => {
      try { await navigator.clipboard.writeText(text); toast("Copied"); } catch { toast("Copy failed: select the text instead"); }
    },
  }, "Copy");
  openModal(`Export: seed ${exported.seed}, turn ${exported.turn}, ${exported.history.length} steps`,
    h("h2", {}, "Game (paste it in Load to come back here)"), h("textarea", { readonly: true }, json), h("div", { class: "row" }, copyButton(json)),
    h("h2", {}, "Unit test skeleton (tests/)"), h("textarea", { readonly: true, rows: 12 }, exported.test), h("div", { class: "row" }, copyButton(exported.test)));
}

function showLoad() {
  const area = h("textarea", { placeholder: '{"seed": 42, "human": 0, "agent": "random", "history": [0, 1, 0]}' });
  openModal("Load a game", h("p", {}, "Paste a game from Export. The agent's next moves may differ from the original game."), area,
    h("div", { class: "row" }, h("button", {
      onclick: () => {
        let game;
        try { game = JSON.parse(area.value); } catch { return toast("This is not valid JSON"); }
        closeModal();
        act("/api/load", game).then(syncControls);
      },
    }, "Load")));
}

function newGame() {
  const human = Number(document.getElementById("seat-input").value);
  const agent = document.getElementById("agent-input").value || page.view?.agent || "random";
  if (agent.startsWith("policy:model=")) toast(page.options.desktopToken ? "Loading the model…" : "Loading the model (downloaded the first time)…");
  act("/api/new", {
    human, agent,
    deck: document.getElementById("deck-input").value, agent_deck: document.getElementById("agent-deck-input").value,
  });
}

// ------------------------------------------------------------------ matchup and opponent

function deckLabel(name) {
  return name ? name.charAt(0).toUpperCase() + name.slice(1) : "";
}

// The decks, the built-in agents and the published models with the matchups each one plays.
// A server started before /api/options existed still serves this page: offer what it can play.
async function loadOptions() {
  try {
    page.options = await api("/api/options");
  } catch {
    page.options = { decks: ["absolutions"], agents: ["random", "greedy", "greedy_v1", "greedy_v2"], models: [] };
    toast("This game server is older than the page: restart it to choose decks and trained models");
  }
  for (const id of ["deck-input", "agent-deck-input"]) {
    document.getElementById(id).replaceChildren(...page.options.decks.map((deck) => h("option", { value: deck }, deckLabel(deck))));
  }
}

// The opponents that can play the chosen matchup: a built-in agent the matchups whose two decks it knows
// (any deck when the server doesn't say), a published model only the sides data/models.json lists for it.
// `keep` stays selected when it can still play.
function fillOpponents(keep) {
  if (!page.options) return;
  const deck = document.getElementById("deck-input").value;
  const agentDeck = document.getElementById("agent-deck-input").value;
  const knows = (name) => {
    const decks = (page.options.agent_decks || {})[name];
    return !decks || (decks.includes(deck) && decks.includes(agentDeck));
  };
  const choices = page.options.agents.filter(knows).map((name) => ({ value: name, label: name }));
  for (const model of page.options.models) {
    if (model.plays.some((side) => side.deck === agentDeck && side.against === deck)) {
      const by = model.author ? ` by ${model.author}` : "";
      choices.push({ value: `policy:model=${model.id}`, label: `${model.id} (trained${by})`, title: model.notes });
    }
  }
  // An agent from the command line (a local checkpoint, settings) plays the decks of its agent.
  if (keep && !keep.startsWith("policy:model=") && knows(keep.split(":")[0]) && !choices.some((choice) => choice.value === keep)) {
    choices.push({ value: keep, label: keep });
  }
  const select = document.getElementById("agent-input");
  select.replaceChildren(...choices.map((choice) => h("option", { value: choice.value, title: choice.title || null, "data-label": choice.label }, choice.label)));
  select.value = choices.some((choice) => choice.value === keep) ? keep : choices[0].value;
  shortenOpponent(true);
}

// The opponent select shows at most OPPONENT_CHARS characters of its choice while closed, and the
// full names while open. A select is as wide as its longest option, so every option is cut while
// closed; while open, the select keeps that width and only its list shows the full names.
const OPPONENT_CHARS = 10;

function shortenOpponent(short) {
  const select = document.getElementById("agent-input");
  select.style.width = short ? "" : `${select.offsetWidth}px`;
  for (const option of select.options) {
    const label = option.dataset.label || option.textContent;
    option.textContent = short && label.length > OPPONENT_CHARS ? `${label.slice(0, OPPONENT_CHARS)}…` : label;
  }
  select.title = select.selectedOptions[0]?.dataset.label || "";
}

// The seat of the next game, written on the label of your deck.
function showSeat() {
  document.getElementById("seat-label").textContent = `You are P${document.getElementById("seat-input").value}`;
}

function setupAdvancedMenu() {
  const button = document.getElementById("advanced");
  const menu = document.getElementById("advanced-menu");
  const open = (show) => { menu.hidden = !show; button.setAttribute("aria-expanded", String(show)); };
  button.addEventListener("click", () => open(menu.hidden));
  document.addEventListener("click", (event) => { if (!event.target.closest(".menu")) open(false); });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") open(false); });
  for (const id of ["export", "load", "version"]) document.getElementById(id).addEventListener("click", () => open(false));
}

// A release check should never delay loading the board or interrupt a game.
function setupUpdates() {
  const banner = document.getElementById("update");
  const version = document.getElementById("version");
  let timer, dismissed, pending = false;
  version.onclick = () => { dismissed = null; check(undefined, true); };

  async function check(download, manual = false) {
    if (pending) return;
    pending = true;
    clearTimeout(timer);
    try {
      const info = await api("/api/update", download);
      const { state, current, tag, run, size, received } = info;
      if (state === "disabled") return;
      version.hidden = false;
      version.textContent = `Version ${current}`;
      version.title = "Show update status";
      if (state !== "ready") timer = setTimeout(() => check(undefined, manual && state === "checking"), info.poll * 1000);

      banner.hidden = true;
      if (state === "checking") return;
      if (state === "offline" || state === "current") {
        if (manual) toast(state === "offline" ? "Could not reach GitHub. Will retry automatically." : "Up to date");
        return;
      }
      if (dismissed === run) return;
      const hide = () => { dismissed = run; banner.hidden = true; };
      if (state === "downloading") {
        banner.replaceChildren(
          received === size ? `Preparing ${tag}…` : `Downloading ${tag} · ${Math.floor(100 * received / size)}%`,
          h("progress", { value: received, max: size, "aria-label": "Download progress" }));
      } else if (state === "ready") {
        banner.replaceChildren(`${tag} is ready. After your game, quit and reopen the app.`,
          h("button", { onclick: hide }, "Got it"));
      } else {
        const failed = state === "failed";
        const label = failed ? "Retry" : "Download";
        const message = failed ? `Could not install ${tag}. Still using ${current}.`
          : `Update available · ${current} → ${tag}. Applies on next launch.`;
        const button = h("button", { class: "primary", onclick: () => check({ run }) },
          `${label} (${(size / 1048576).toFixed(1)} MiB)`);
        banner.replaceChildren(message, button, h("button", { onclick: hide }, "Later"));
      }
      banner.hidden = false;
    } catch (error) {
      if (manual || download) toast(error.message);
      timer = setTimeout(() => check(), 5000);
    } finally {
      pending = false;
    }
  }
  check();
}

// The controls of the next game, set to the current one.
function syncControls() {
  const view = page.view;
  if (!view) return;
  document.getElementById("seat-input").value = String(view.human);
  showSeat();
  document.getElementById("deck-input").value = view.deck || "absolutions";
  document.getElementById("agent-deck-input").value = view.agent_deck || "absolutions";
  fillOpponents(view.agent);
}

// ------------------------------------------------------------------ card preview on hover

function setupPreview() {
  const preview = document.getElementById("preview");
  const image = preview.querySelector("img");
  document.addEventListener("mouseover", (event) => {
    const card = event.target.closest?.(".card[data-name]");
    if (!card || !page.cards[card.dataset.name]) { preview.hidden = true; return; }
    image.src = page.cards[card.dataset.name].image;
    image.alt = card.dataset.name;
    // Inside the board, on the half away from the pointer, so it never hides the options.
    const board = document.getElementById("board").getBoundingClientRect();
    const width = preview.offsetWidth || 300;
    const pointerOnLeft = event.clientX < board.left + board.width / 2;
    preview.style.left = `${Math.max(8, pointerOnLeft ? board.right - width - 8 : board.left + 8)}px`;
    preview.hidden = false;
  });
  document.addEventListener("mouseout", (event) => {
    if (event.target.closest?.(".card[data-name]") && !event.relatedTarget?.closest?.(".card[data-name]")) preview.hidden = true;
  });
}

// ------------------------------------------------------------------ start

function setupDesktop(token) {
  const fr = navigator.language.startsWith("fr");
  const connect = () => new EventSource("/api/tab?token=" + encodeURIComponent(token));
  let tab = connect();
  window.addEventListener("pagehide", () => tab.close());
  window.addEventListener("pageshow", (event) => { if (event.persisted) tab = connect(); });

  const quit = h("button", { id: "quit" }, fr ? "Quitter" : "Quit");
  document.querySelector(".controls").append(quit);
  quit.addEventListener("click", async () => {
    if (!confirm(fr
      ? "Quitter le jeu dans tous les onglets ? La partie en cours sera perdue."
      : "Quit the game in all tabs? Your current game will be lost.")) return;
    quit.disabled = true;
    try {
      await api("/api/quit", { token });
      tab.close();
      const message = fr ? "Jeu arrêté. Vous pouvez fermer cet onglet." : "Game stopped. You can close this tab.";
      document.body.replaceChildren(h("main", { class: "stopped" }, h("p", { role: "status" }, message)));
    } catch (error) {
      quit.disabled = false;
      toast(error.message);
    }
  });
}

function setup() {
  document.getElementById("new-game").addEventListener("click", newGame);
  for (const id of ["deck-input", "agent-deck-input"]) {
    document.getElementById(id).addEventListener("change", () => fillOpponents(document.getElementById("agent-input").value));
  }
  document.getElementById("undo").addEventListener("click", () => act("/api/undo"));
  document.getElementById("export").addEventListener("click", showExport);
  document.getElementById("load").addEventListener("click", showLoad);
  document.getElementById("seat-input").addEventListener("change", showSeat);
  setupAdvancedMenu();
  setupUpdates();
  const opponent = document.getElementById("agent-input");
  // Full names before the list opens (pointer or keyboard), short again once it is closed.
  opponent.addEventListener("mousedown", () => shortenOpponent(false));
  opponent.addEventListener("focus", () => shortenOpponent(false));
  opponent.addEventListener("change", () => opponent.blur());
  opponent.addEventListener("blur", () => shortenOpponent(true));
  document.getElementById("modal-close").addEventListener("click", closeModal);
  document.getElementById("modal").addEventListener("click", (event) => { if (event.target.id === "modal") closeModal(); });
  document.getElementById("reveal").addEventListener("change", (event) => {
    page.reveal = event.target.checked;
    writeSetting("reveal", page.reveal);
    if (page.busy) {  // the replay was drawn with the other setting: end it, then draw again
      page.refreshAfter = true;
      skipReplay();
    } else {
      refresh();
    }
  });
  const speed = document.getElementById("replay-speed");
  speed.value = String(page.replayPause);
  speed.addEventListener("change", () => {
    page.replayPause = Number(speed.value);
    writeSetting("replayPause", page.replayPause);
  });
  document.getElementById("show-choices").addEventListener("change", (event) => {
    page.showChoices = event.target.checked;
    writeSetting("showChoices", page.showChoices);
    renderLog();
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.matches("input:not([type=checkbox]), textarea, select") ||event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === " " && page.replaying) {
      event.preventDefault();
      togglePause();
    } else if (event.key === "Escape") {
      if (page.replaying) skipReplay();
      else if (!document.getElementById("modal").hidden) closeModal();
      else if (page.filter) { page.filter = null; render(page.view); }
    } else if (!document.getElementById("modal").hidden) {
      return;
    } else if (event.key === "u" && page.view?.can_undo) {
      act("/api/undo");
    } else if (/^[1-9]$/.test(event.key)) {
      document.querySelector(`#decision .option[data-shortcut="${event.key}"]`)?.click();
    }
  });
  setupPreview();
}

(async function start() {
  setup();
  try {
    page.cards = await api("/api/cards");
    await refresh();
    await loadOptions();
    if (page.options.desktopToken) setupDesktop(page.options.desktopToken);
    syncControls();
    if (page.options.puzzles) await puzzles.show(0);
  } catch (error) {
    toast("Cannot reach the server: " + error.message);
  }
})();
