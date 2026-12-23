# DJ Graph UI rules

Rules Martynas set on 18 Dec 2026. Every screen is checked against them before it's shown.

1. **Text fits its box.** No label, value or button text may be cut off or spill out of its container. Long names may end in "…" only where that's intended (track titles, artists). Checked automatically: any element whose text is wider than its box, without an intended "…", fails.
2. **Things are centred properly.** Icons and symbols sit in the exact centre of their buttons and bubbles, and text is centred in its card. Checked automatically: an icon more than 0.75 px off the centre of its button fails.
3. **Use symbols people already know.** Icons follow the shapes most apps use (undo ↶ as a curved arrow, ▶ play, ■ stop, + add, − remove), so muscle memory works. Icons come from one open-source set (Lucide).
4. **A highlighted row does its action when clicked anywhere on it,** not only on its small button, except where that would be risky (removing asks for a second click).
5. **Few words on screen.** Hints are a few words, and only where needed. Explanations live in the "?" layer, which labels each part of the current screen and is switched on and off from the header.
6. **No redraw under the mouse.** Nothing may replace a slider or control while it's being dragged.
7. **Check memory and storage.** Every change is checked for memory or disk use that keeps growing.
