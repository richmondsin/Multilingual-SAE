// Charts of the project page. All numbers come from the paper's tables or from the result files in this repository.
(() => {
  const q = id => document.getElementById(id);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const PLAY = '<svg viewBox="0 0 24 24"><path d="M8 5l11 7-11 7z"/></svg>', PAUSE = '<svg viewBox="0 0 24 24"><path d="M8 5v14M16 5v14"/></svg>';

  // code, English name, own name, group; ordered by SAE activation at layer 20
  const LANG = [["en", "English", "English", "en"], ["es", "Spanish", "Español", "hi"], ["it", "Italian", "Italiano", "hi"], ["id", "Indonesian", "Bahasa Indonesia", "lo"],
    ["ca", "Catalan", "Català", "lo"], ["zh", "Chinese", "中文", "hi"], ["ru", "Russian", "Русский", "hi"], ["hi", "Hindi", "हिन्दी", "lo"], ["ml", "Malayalam", "മലയാളം", "lo"], ["mr", "Marathi", "मराठी", "lo"]];
  const OTHER = LANG.slice(1);
  // cosine similarity to English for layers 0 to 25 (folder 04, residual_similarity_results)
  const SIM = {
    zh: [0.812, 0.905, 0.834, 0.844, 0.857, 0.848, 0.835, 0.833, 0.837, 0.845, 0.892, 0.882, 0.869, 0.816, 0.841, 0.815, 0.815, 0.835, 0.823, 0.844, 0.885, 0.861, 0.832, 0.788, 0.589, 0.591],
    ru: [0.805, 0.915, 0.849, 0.864, 0.877, 0.865, 0.853, 0.847, 0.852, 0.849, 0.893, 0.885, 0.878, 0.824, 0.846, 0.818, 0.816, 0.847, 0.833, 0.852, 0.895, 0.874, 0.853, 0.808, 0.654, 0.677],
    es: [0.866, 0.945, 0.915, 0.926, 0.934, 0.931, 0.925, 0.923, 0.922, 0.928, 0.95, 0.946, 0.944, 0.913, 0.935, 0.904, 0.906, 0.919, 0.913, 0.919, 0.938, 0.917, 0.892, 0.857, 0.789, 0.792],
    it: [0.84, 0.934, 0.901, 0.918, 0.931, 0.928, 0.924, 0.924, 0.923, 0.925, 0.946, 0.943, 0.94, 0.91, 0.925, 0.898, 0.895, 0.911, 0.903, 0.911, 0.934, 0.904, 0.877, 0.83, 0.79, 0.809],
    id: [0.841, 0.926, 0.879, 0.893, 0.905, 0.901, 0.9, 0.898, 0.895, 0.902, 0.931, 0.926, 0.926, 0.893, 0.914, 0.88, 0.881, 0.898, 0.893, 0.899, 0.929, 0.909, 0.889, 0.853, 0.813, 0.835],
    ca: [0.808, 0.91, 0.859, 0.876, 0.89, 0.889, 0.886, 0.887, 0.881, 0.893, 0.925, 0.921, 0.92, 0.883, 0.91, 0.87, 0.868, 0.888, 0.879, 0.886, 0.918, 0.899, 0.875, 0.837, 0.788, 0.791],
    ml: [0.615, 0.828, 0.698, 0.714, 0.752, 0.746, 0.736, 0.743, 0.753, 0.754, 0.824, 0.815, 0.809, 0.737, 0.753, 0.729, 0.712, 0.767, 0.737, 0.766, 0.835, 0.811, 0.782, 0.73, 0.632, 0.765],
    mr: [0.571, 0.784, 0.649, 0.671, 0.702, 0.705, 0.697, 0.69, 0.693, 0.707, 0.795, 0.794, 0.782, 0.721, 0.776, 0.71, 0.704, 0.751, 0.725, 0.746, 0.817, 0.801, 0.767, 0.711, 0.639, 0.697],
    hi: [0.751, 0.884, 0.786, 0.799, 0.817, 0.808, 0.79, 0.796, 0.801, 0.804, 0.866, 0.855, 0.847, 0.784, 0.812, 0.776, 0.771, 0.809, 0.788, 0.811, 0.868, 0.85, 0.827, 0.781, 0.664, 0.736]
  };
  // mean SAE activation relative to English at layer 20, in % (folder 02, 7_gemma_analysis.ipynb)
  const ACT = { en: 100, zh: 30.7, ru: 28.0, es: 55.4, it: 54.8, id: 41.0, ca: 33.1, mr: 3.6, ml: 7.8, hi: 9.9 };
  // Table 1: activation difference between the two groups, layers 0 to 25
  const GAP = [18.06, 21.31, 21.82, 23.59, 24.89, 25.77, 26.27, 25.55, 24.84, 23.41, 23.59, 22.25, 21.60, 20.52, 20.49, 22.25, 21.54, 21.68, 22.64, 23.67, 23.15, 22.64, 23.20, 22.80, 20.75, 19.89];
  // Table 2: accuracy in % on ARC-Challenge, HellaSwag, MMLU
  const ACC = { en: [53.67, 76.23, 49.15], zh: [42.22, 54.98, 40.71], ru: [37.90, 54.54, 40.22], es: [45.07, 62.95, 44.57], it: [43.91, 57.72, 43.70],
    id: [40.14, 55.92, 42.30], ca: [38.71, 50.24, 42.16], mr: [26.16, 30.99, 31.54], ml: [26.34, 29.44, 29.05], hi: [30.47, 39.77, 35.85] };
  const BENCH = [["ARC-Challenge", "10-shot"], ["HellaSwag", "10-shot"], ["MMLU", "5-shot"]];
  // Table 3: activation improvement and English retention in % at layer 20
  const TUNE = { ml: [87.69, 90.40], hi: [86.32, 91.90], mr: [93.87, 92.81], ca: [63.22, 92.96], id: [56.58, 90.46], it: [43.48, 91.82], es: [43.71, 91.02], ru: [70.08, 90.70], zh: [66.93, 93.17] };

  // ---------- hero: the same ten languages under four measures
  const CH = [
    ["Embeddings", "Cosine similarity to English, layer 20", "To its embeddings, a phrase and its translations look almost the same.", c => c === "en" ? [100, "1.00"] : [SIM[c][20] * 100, SIM[c][20].toFixed(2)]],
    ["SAE features", "SAE activation relative to English, layer 20", "The features inside the model respond far more weakly, above all in Hindi, Malayalam and Marathi.", c => [ACT[c], ACT[c].toFixed(c === "en" ? 0 : 1) + "%"]],
    ["Accuracy", "ARC-Challenge accuracy", "Languages with weaker activations also score lower. Random guessing gives 25%.", c => [ACC[c][0], ACC[c][0].toFixed(2) + "%"]],
    ["Fine-tuning", "Activation improvement after fine-tuning, layer 20", "Fine-tuning raises the activations of all nine languages, and English keeps at least 90% of its own.", c => c === "en" ? [90.4, "≥90% kept"] : [TUNE[c][0], "+" + TUNE[c][0].toFixed(2) + "%"]],
  ];
  function film() {
    q("film-canvas").innerHTML = LANG.map(([c, en, own, g]) => `<div class="lrow ${g}" data-c="${c}"><span class="lname">${en}${own !== en ? `<i lang="${c}">${own}</i>` : ""}</span><span class="ltrack"><span class="lfill" style="width:0"></span></span><span class="lval"></span></div>`).join("");
    q("film-ch").innerHTML = CH.map((c, i) => `<button type="button" data-i="${i}"><i></i><span>${i + 1}</span>${c[0]}</button>`).join("");
    const rows = [...q("film-canvas").children], tabs = [...q("film-ch").children], play = q("film-play"), DUR = 6000;
    let ch = -1, t = 0, last = 0, on = !still, seen = true;
    const show = i => {
      ch = i; t = 0;
      q("film-what").textContent = CH[i][1];
      const cap = q("film-cap"); cap.textContent = CH[i][2]; cap.classList.remove("in"); void cap.offsetWidth; cap.classList.add("in");
      rows.forEach(r => { const [w, txt] = CH[i][3](r.dataset.c); r.querySelector(".lfill").style.width = w + "%"; r.querySelector(".lval").textContent = txt; });
      tabs.forEach((b, k) => { b.classList.toggle("on", k === i); b.setAttribute("aria-pressed", k === i); b.firstChild.style.transform = `scaleX(${k < i || (k === i && !on) ? 1 : 0})`; });
    };
    const setOn = v => { on = v; play.innerHTML = on ? PAUSE : PLAY; play.setAttribute("aria-label", on ? "Pause" : "Play"); };
    const tick = now => {
      const dt = Math.min(100, now - last); last = now;
      if (on && seen && !document.hidden) { t += dt; tabs[ch].firstChild.style.transform = `scaleX(${Math.min(1, t / DUR)})`; if (t >= DUR) show((ch + 1) % CH.length); }
      requestAnimationFrame(tick);
    };
    play.onclick = () => setOn(!on);
    tabs.forEach(b => b.onclick = () => { setOn(false); show(+b.dataset.i); });
    setOn(on); requestAnimationFrame(() => show(0));
    if ("IntersectionObserver" in window) new IntersectionObserver(e => { seen = e[0].isIntersecting; }).observe(q("film"));
    requestAnimationFrame(n => { last = n; tick(n); });
  }

  // ---------- bars
  const bar = (name, g, x, max, txt) => `<div class="bar-row ${g}" role="img" aria-label="${name}: ${txt}"><span class="bar-name">${name}</span><span class="bar-track"><span class="bar-fill" style="width:${(x / max * 100).toFixed(2)}%"></span><span class="bar-val" style="left:${(x / max * 100).toFixed(2)}%">${txt}</span></span></div>`;
  function accuracy() {
    const max = 80, names = `<div class="chart names" aria-hidden="true"><div class="chart-head"></div><div class="bars">${LANG.map(l => `<div class="bar-row"><span class="bar-name">${l[1]}</span></div>`).join("")}</div></div>`;
    q("acc").innerHTML = names + BENCH.map(([n, s], b) => `<div class="chart"><div class="chart-head"><h3>${n}</h3><span>${s}</span></div><div class="bars" style="--base:${25 / max * 100}%">${LANG.map(l => bar(l[1], l[3], ACC[l[0]][b], max, ACC[l[0]][b].toFixed(2))).join("")}</div></div>`).join("");
  }
  function dumbbell() {
    const ax = `<div class="dumb-axis" aria-hidden="true"><span></span><div>${[0, 20, 40, 60, 80, 100].map(v => `<i style="left:${v}%">${v}%</i>`).join("")}</div></div>`;
    q("dumb").innerHTML = ax + OTHER.map(([c, n, , g]) => { const s = SIM[c][20] * 100, a = ACT[c];
      return `<div class="dumb-row" role="img" aria-label="${n}: similarity ${s.toFixed(1)}%, activation ${a}%"><span class="dumb-name">${n}</span><div class="dumb-track"><span class="dumb-line" style="left:${a}%;width:${(s - a).toFixed(1)}%"></span><span class="dumb-dot hollow" style="left:${s.toFixed(1)}%"></span><span class="dumb-dot ${g}" style="left:${a}%"></span><span class="dumb-val" style="left:${a}%">${a.toFixed(1)}</span></div></div>`; }).join("");
  }
  function tuning() {
    const o = [...OTHER].sort((a, b) => TUNE[b[0]][0] - TUNE[a[0]][0]);
    q("gain").innerHTML = o.map(l => bar(l[1], l[3], TUNE[l[0]][0], 100, "+" + TUNE[l[0]][0].toFixed(2))).join("");
    q("keep").innerHTML = o.map(l => bar(l[1], "en", TUNE[l[0]][1], 100, TUNE[l[0]][1].toFixed(2))).join("");
  }

  // ---------- line charts and the scatter, drawn at the width of their box so that the text keeps its size
  const path = (v, X, Y) => v.map((y, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(y).toFixed(1)}`).join("");
  function lines(el, o) {
    const W = Math.max(280, el.clientWidth), H = o.h, L = 40, R = 14, T = 10, B = 34;
    const X = i => L + i / 25 * (W - L - R), Y = v => T + (o.max - v) / (o.max - o.min) * (H - T - B);
    let s = o.ticks.map(v => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${o.fmt(v)}</text>`).join("");
    s += [0, 5, 10, 15, 20, 25].map(i => `<text x="${X(i)}" y="${H - 14}" text-anchor="middle">${i}</text>`).join("") + `<text class="title" x="${W - R}" y="${H}" text-anchor="end">layer</text>`;
    s += o.series.map(([v, c]) => `<path class="ln ${c}" d="${path(v, X, Y)}"/>`).join("");
    (o.marks || []).forEach(([i, txt, dy, anchor]) => { s += `<circle class="ink" cx="${X(i)}" cy="${Y(o.series[0][0][i])}" r="5"/><text class="mark" x="${X(i)}" y="${Y(o.series[0][0][i]) + dy}" text-anchor="${anchor}">${txt}</text>`; });
    if (o.at != null) s += `<line class="cursor" x1="${X(o.at)}" x2="${X(o.at)}" y1="${T}" y2="${H - B}"/>` + o.series.map(([v, c]) => `<circle class="${c}" cx="${X(o.at)}" cy="${Y(v[o.at])}" r="4.5"/>`).join("");
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.label}">${s}</svg>`;
    if (o.pick) { const svg = el.firstChild, go = e => { const r = svg.getBoundingClientRect(); o.pick(Math.max(0, Math.min(25, Math.round(((e.clientX - r.left) / r.width * W - L) / (W - L - R) * 25)))); };
      svg.onpointermove = e => { if (e.pointerType === "mouse" || e.buttons) go(e); }; svg.onclick = go; }
  }
  const pctFmt = v => v + "%";
  const gapFig = () => lines(q("gap"), { h: 300, min: 16, max: 28, ticks: [16, 20, 24, 28], fmt: pctFmt, series: [[GAP, "ink"]], marks: [[6, "26.27%", -14, "middle"], [25, "19.89%", 24, "end"]], label: "Activation gap between the two language groups in each layer. It peaks at 26.27% in layer 6 and is 19.89% in layer 25." });

  let bench = 0;
  function scatter() {
    const el = q("scatter"), W = Math.max(280, el.clientWidth), H = 340, L = 44, R = 18, T = 14, B = 46;
    const r = [[24, 48, [25, 30, 35, 40, 45]], [26, 66, [30, 40, 50, 60]], [28, 46, [30, 35, 40, 45]]][bench];
    const X = v => L + v / 60 * (W - L - R), Y = v => T + (r[1] - v) / (r[1] - r[0]) * (H - T - B);
    let s = r[2].map(v => `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}%</text>`).join("");
    s += [0, 20, 40, 60].map(v => `<text x="${X(v)}" y="${H - 26}" text-anchor="middle">${v}%</text>`).join("") + `<text class="title" x="${W - R}" y="${H - 6}" text-anchor="end">SAE activation relative to English</text>`;
    // where each label sits (up, down, left; right by default), so that none covers a dot at phone width
    const at = [{ mr: "u", es: "l", it: "l", ru: "l", zh: "u" }, { mr: "u", es: "l", it: "u", ru: "l", id: "d", zh: "u" }, { mr: "u", es: "l", it: "d", ru: "l", id: "d", ca: "u", zh: "dr" }][bench];
    s += OTHER.map(([c, n, , g]) => { const x = X(ACT[c]), y = Y(ACC[c][bench]), [dx, dy, a] = { u: [0, -13, "middle"], d: [0, 21, "middle"], dr: [4, 20, "start"], l: [-12, 4, "end"] }[at[c]] || [12, 4, "start"];
      return `<circle class="${g}" cx="${x}" cy="${y}" r="7"/><text class="mark" x="${x + dx + (c === "mr" ? 8 : 0)}" y="${y + dy}" text-anchor="${a}">${n}</text>`; }).join("");
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${BENCH[bench][0]} accuracy against SAE activation at layer 20 for nine languages">${s}</svg>`;
  }

  // ---------- layer explorer
  let layer = 6;
  function explore(l) {
    layer = l; q("layer").value = l; q("layer-out").textContent = "Layer " + l;
    lines(q("ex-sim"), { h: 280, min: .5, max: 1, ticks: [.5, .6, .7, .8, .9, 1], fmt: v => v.toFixed(1), series: OTHER.map(([c, , , g]) => [SIM[c], g]), at: l, pick: explore, label: "Cosine similarity to English in each layer for nine languages" });
    lines(q("ex-gap"), { h: 190, min: 16, max: 28, ticks: [16, 20, 24, 28], fmt: pctFmt, series: [[GAP, "ink"]], at: l, pick: explore, label: "Activation gap in each layer" });
    q("ex-big").textContent = GAP[l].toFixed(2) + "%";
    const bars = q("ex-bars");
    if (!bars.children.length) bars.innerHTML = OTHER.map(x => bar(x[1], x[3], 0, 1, "")).join("");
    OTHER.forEach((x, i) => { const v = SIM[x[0]][l], r = bars.children[i], w = (v * 100).toFixed(1) + "%"; r.querySelector(".bar-fill").style.width = w; const t = r.querySelector(".bar-val"); t.style.left = w; t.textContent = v.toFixed(2); r.setAttribute("aria-label", `${x[1]}: ${v.toFixed(2)}`); });
  }

  film(); accuracy(); dumbbell(); tuning(); gapFig(); scatter(); explore(6);
  q("layer").oninput = e => explore(+e.target.value);
  q("bench-seg").querySelectorAll("button").forEach((b, i, all) => b.onclick = () => { bench = i; all.forEach(x => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); }); scatter(); });
  let w = innerWidth; addEventListener("resize", () => { if (innerWidth !== w) { w = innerWidth; gapFig(); scatter(); explore(layer); } });

  // ---------- figures rise into view, the top bar marks the section, the citation can be copied
  if (!still && "IntersectionObserver" in window) {
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { rootMargin: "0px 0px -7% 0px" });
    document.querySelectorAll("[data-rv]").forEach(e => { e.classList.add("rv"); io.observe(e); });
  }
  if ("IntersectionObserver" in window) {
    const links = [...document.querySelectorAll(".topnav nav a")];
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.hash === "#" + e.target.id)); }), { rootMargin: "-30% 0px -60% 0px" });
    document.querySelectorAll("section[id]").forEach(s => io.observe(s));
  }
  q("copy-bib").onclick = async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText(q("bib-code").textContent); b.textContent = "Copied"; } catch { b.textContent = "Select the text"; } setTimeout(() => { b.textContent = "Copy"; }, 1600); };
})();
