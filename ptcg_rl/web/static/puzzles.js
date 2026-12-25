"use strict";

// The server keeps the regular game intact. A puzzle only asks for one decision.
const puzzles = {
  current: null,
  answers: new Map(),

  async show(number) {
    if (page.busy) return;
    page.busy = true;
    try {
      const view = number === null
        ? await api(`/api/state?reveal=${page.reveal ? 1 : 0}`)
        : await api("/api/puzzle", { number });
      this.current = number;
      page.filter = page.damage = page.logMark = null;
      closeModal();
      document.body.classList.toggle("solving", number !== null);
      render(view);
      this.navigation();
    } catch (error) {
      toast(error.message);
    } finally {
      page.busy = false;
    }
  },

  navigation() {
    const bar = document.getElementById("puzzles");
    const { count, checkpoint } = page.options.puzzles;
    if (this.current === null) {
      bar.replaceChildren(h("button", { onclick: () => this.show(0) }, "Puzzles"));
      return;
    }
    const score = [...this.answers.values()].filter(Boolean).length;
    bar.replaceChildren(
      h("b", {}, "Puzzles"),
      ...Array.from({ length: count }, (_, i) => h("button", {
        "aria-current": i === this.current ? "step" : null,
        "aria-label": `Puzzle ${i + 1}`,
        onclick: () => this.show(i),
      }, i + 1, this.answers.has(i) ? (this.answers.get(i) ? " ✓" : " ×") : "")),
      h("span", { title: "First answers" }, `${score}/${count} correct`),
      h("span", { class: "checkpoint" }, checkpoint),
      h("button", { onclick: () => this.show(null) }, "Return to game"));
  },

  async answer(choice) {
    if (page.busy) return;
    page.busy = true;
    let next;
    try {
      const number = this.current;
      const result = await api("/api/puzzle", { number, choice });
      if (!this.answers.has(number)) this.answers.set(number, result.correct);
      this.navigation();
      const count = page.options.puzzles.count;
      next = Array.from({ length: count }, (_, i) => (number + i + 1) % count).find(i => !this.answers.has(i));
      const q = value => (value > 0 ? "+" : "") + value.toFixed(3);
      const message = [
        h("strong", {}, result.correct ? "Congratulations!" : "The road to the Indigo League is long for every Trainer!"),
        h("p", {}, "Best move in simulation: ", h("b", {}, result.best), ` (Q = ${q(result.bestQ)}).`),
        !result.correct && h("p", {}, "Your move: ", result.chosen, ` (Q = ${q(result.chosenQ)}).`),
        result.policy !== result.best && h("p", {}, "The policy alone preferred ", h("b", {}, result.policy), "."),
        h("p", { class: "oak-prompt" }, `${result.rollouts} games per move with hidden cards reshuffled. Q averages +1 for a win, 0 for a draw and −1 for a loss.`),
      ];
      const action = await oakDialog(message, next === undefined ? "Finish" : "Next puzzle", "Review");
      if (action !== "primary") return;
    } catch (error) {
      toast(error.message);
      return;
    } finally {
      page.busy = false;
    }
    await this.show(next ?? null);
  },
};
