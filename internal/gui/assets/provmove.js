// renderMove: the move of a built-in subscription onto its community plugin;
// loaded on demand when a movable subscription's editor opens, so it weighs
// nothing on the core. moveSaid keeps its state through a redraw.
const moveSaid = {}; // provider id → { busy } or { why }
window.renderMove = function renderMove(p) {
  const m = p.move;
  const box = el("div", "stack move");
  const onPlugin = m.state === "plugin";
  const said = el("div", "", onPlugin
    ? t("The community {name} plugin, with the accounts you had here.", { name: p.name })
    : t("magpie's built-in · or the community {name} plugin, with the same accounts", { name: p.name }));
  said.title = m.package; // the npm package: for the curious, not the sentence
  const why = el("div", "move-why");
  why.setAttribute("role", "alert");
  const say = (text) => { why.textContent = text; why.hidden = !text; };
  // a failure said stands only while the move's state is the one it failed
  // from: once a move lands another way (the hourly hand-over), it's gone
  if (moveSaid[p.id]?.why && moveSaid[p.id].state !== m.state) delete moveSaid[p.id];
  const going = moveSaid[p.id];
  const failed = going?.why || m.state === "failed" && (m.why || m.error) && t("It stays built-in: {error}", { error: moveWhy(m, p) });
  say(failed || "");
  const idle = () => failed ? t("Try again") : t("Move to the plugin");
  // a button, not a line of text: it changes what runs the subscription
  const b = el("button", "text action", going?.busy || idle());
  b.disabled = b.classList.toggle("busy", !!going?.busy);
  b.onclick = async () => {
    b.classList.add("busy");
    b.disabled = true;
    say("");
    b.textContent = t("Installing the plugin and checking each account…");
    moveSaid[p.id] = { busy: b.textContent };
    try {
      // the models as the editor shows them picked, when changed and not
      // saved: the reason a move fails says to untick one there (noting_ever)
      const picks = draft && editing === p.id ? chosenIds() : null;
      const was = pickedOf(p);
      const changed = picks && (picks.length !== was.length || picks.some((id) => !was.includes(id)));
      providers = await api("provider/move", changed ? { id: p.id, models: picks } : { id: p.id });
      delete moveSaid[p.id];
      draft = null; // the provider changed under it
      renderProviders(); // the editor stays open, turned over, where it was
      await movedSay(p);
    } catch (e) {
      moveSaid[p.id] = { state: m.state, why: t("It stays built-in: {error}", { error: moveWhy({ why: e.why, error: e.message }, p) }) };
      if (!box.isConnected) return renderProviders();
      say(moveSaid[p.id].why);
      b.classList.remove("busy");
      b.disabled = false;
      b.textContent = t("Try again");
    }
  };
  box.append(said);
  if (!onPlugin) {
    const note = el("div", "dep-note");
    note.append(el("span", "badge deprecated", t("Deprecated")), el("span", "", t(DEPRECATED_WHY)));
    box.append(note);
  }
  if (!onPlugin) box.append(b, why);
  return field(t("Runs on"), box, onPlugin ? t("magpie's built-in is retired, so this subscription stays on its plugin.") : t("If an account doesn't work through the plugin, nothing changes."));
};
