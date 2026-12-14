// Results figures, same style as Fig. 1: (a) the audit at a glance, a pass/fail grid, and (b) how many events
// check I needs, a dot matrix of repeats passing. Each cell carries a word and a symbol, never colour alone.
// Build: node build_fig_results.js -> fig_glance.pptx, fig_events.pptx ; export with export.ps1
const path = require("path");
const pptxgen = require("pptxgenjs");

const NAVY = "1F2A5C", CARD = "E8EDF6", PANEL = "F4F6FA", EDGE = "CDD4E2", GREY = "6B7280", INK = "222222";
const I_COL = "B9770E", E_COL = "6C3483", R_COL = "117A65", WHITE = "FFFFFF";
const PASS = { fill: "DDF0E6", ink: "14593B", word: "Pass", sym: "✓" };
const FAIL = { fill: "F7DEDA", ink: "8E2A1E", word: "Fail", sym: "✗" };
const PART = { fill: "FBEBC8", ink: "7A5200", word: "Partly", sym: "~" };
const FONT = "Calibri";

function deck(name, w, h) {
  const pres = new pptxgen();
  pres.defineLayout({ name, width: w, height: h });
  pres.layout = name;
  const s = pres.addSlide();
  s.background = { color: WHITE };
  const text = (t, x, y, ww, hh, o = {}) => s.addText(t, { x, y, w: ww, h: hh, fontFace: FONT, fontSize: 7.6, color: INK,
    margin: 0, valign: "middle", isTextBox: true, ...o });
  const box = (x, y, ww, hh, o = {}) => s.addShape(o.round === false ? pres.ShapeType.rect : pres.ShapeType.roundRect,
    { x, y, w: ww, h: hh, rectRadius: o.radius ?? 0.05, fill: { color: o.fill ?? CARD },
      line: { color: o.line ?? (o.fill ?? CARD), width: o.lw ?? 0.5, dashType: o.dash ?? "solid" } });
  const circle = (x, y, d, fill, label, o = {}) => {
    s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: o.line ?? fill, width: o.lw ?? 0.5 } });
    if (label !== undefined) text(label, x, y, d, d, { align: "center", color: o.color ?? WHITE, bold: true, fontSize: o.size ?? 7.6 });
  };
  return { pres, s, text, box, circle };
}

// ---------------------------------------------------------------- (a) the audit at a glance
{
  const { pres, s, text, box, circle } = deck("GLANCE", 7.0, 2.72);
  const LX = 0.10, LW = 2.42;                    // row-label column
  const CX = [2.62, 4.07, 5.52], CW = 1.38;     // three cohort columns
  const HY = 0.08;                               // header top
  // group headers: the two single cancer types against the 17 types
  box(CX[0], HY, CX[1] + CW - CX[0], 0.20, { fill: "EDEFF3" });
  text("Study 1: one cancer type at a time", CX[0], HY, CX[1] + CW - CX[0], 0.20, { align: "center", bold: true, color: NAVY });
  box(CX[2], HY, CW, 0.20, { fill: "EDEFF3" });
  text("Study 2: 17 types together", CX[2], HY, CW, 0.20, { align: "center", bold: true, color: NAVY });
  const cohorts = [["Bladder cancer", "379 patients, 163 events"], ["Breast cancer", "1,060 patients, 139 events"],
    ["17 carcinoma types", "6,937 patients, 1,998 events"]];
  cohorts.forEach(([a, b], j) => {
    text(a, CX[j], HY + 0.25, CW, 0.16, { align: "center", bold: true, fontSize: 8.5, color: NAVY });
    text(b, CX[j], HY + 0.41, CW, 0.14, { align: "center", fontSize: 7.2, color: GREY });
  });
  const rows = [
    ["I", I_COL, "The weights match what the model uses",
      [[PASS, "ρ = 0.95"], [PASS, "ρ = 0.73"], [PASS, "ρ = 0.90"]]],
    ["I", I_COL, "What the model uses matches outcome",
      [[PASS, "ρ = 0.88"], [FAIL, "ρ = −0.27"], [PASS, "ρ = 0.70"]]],
    ["E", E_COL, "Image features are linked to outcome",
      [[FAIL, "0 of 2 primary families"], [PART, "1 of 2 primary families"], [PASS, "2 of 2 primary families"]]],
    ["R", R_COL, "Errors can be predicted",
      [[FAIL, "no test passes"], [PASS, "AUROC 0.67"], [PASS, "beats no skill in 10 of 12"]]],
    ["R", R_COL, "The model performs differently in flagged groups",
      [[FAIL, "0 of 34 groups"], [PART, "3 of 125 groups"], [PART, "7 of 12 settings"]]],
  ];
  const RY = 0.72, RH = 0.36, GAP = 0.03;
  rows.forEach(([letter, col, label, cells], i) => {
    const y = RY + i * (RH + GAP);
    box(LX, y, LW, RH, { fill: PANEL });
    circle(LX + 0.07, y + RH / 2 - 0.12, 0.24, col, letter, { size: 9 });
    text(label, LX + 0.38, y, LW - 0.44, RH, { fontSize: 8 });
    cells.forEach(([st, note], j) => {
      box(CX[j], y, CW, RH, { fill: st.fill });
      text([{ text: st.sym + " " + st.word, options: { bold: true, color: st.ink, fontSize: 8.5, breakLine: true } },
            { text: note, options: { color: INK, fontSize: 7.2 } }], CX[j], y, CW, RH, { align: "center" });
    });
  });
  // a thin rule between the single-type columns and the 17-type column
  const x = CX[2] - 0.035, y1 = HY, y2 = RY + 5 * (RH + GAP) - GAP;
  s.addShape(pres.ShapeType.line, { x, y: y1, w: 0, h: y2 - y1, line: { color: EDGE, width: 1.0, dashType: "dash" } });
  pres.writeFile({ fileName: path.join(__dirname, "fig_glance.pptx") }).then((f) => console.log("wrote", f));
}

// ---------------------------------------------------------------- (b) how many events check I needs
{
  const { pres, s, text, box, circle } = deck("EVENTS", 7.0, 1.86);
  const LX = 0.10, LW = 2.32;
  const sizes = ["150", "300", "600", "1,200"];
  const CX = [2.55, 3.45, 4.35, 5.25], CW = 0.85;
  const FX = 6.22, FW = 0.68;                     // the full cohort, one run
  // the band where the check passes (2 of 3 repeats or more)
  box(CX[2] - 0.05, 0.06, CX[3] + CW - CX[2] + 0.10 + (FX + FW - CX[3] - CW), 1.30, { fill: "EEF7F2", line: "B9DCC8", lw: 0.75 });
  text("passes (at least 2 of 3)", CX[2] - 0.05, 0.08, 2.0, 0.14, { fontSize: 7.2, italic: true, color: PASS.ink });
  text("Events in the training cohort", LX, 0.38, LW, 0.18, { align: "right", fontSize: 7.6, italic: true, color: GREY });
  sizes.forEach((sz, j) => text(sz, CX[j], 0.38, CW, 0.18, { align: "center", bold: true, fontSize: 9, color: NAVY }));
  text("All 1,998", FX, 0.38, FW, 0.18, { align: "center", bold: true, fontSize: 9, color: NAVY });
  text("one run", FX, 0.24, FW, 0.14, { align: "center", fontSize: 7.2, color: GREY });
  const rows = [["The weights match what the model uses", [1, 1, 2, 3], true],
                ["What the model uses matches outcome", [0, 1, 2, 3], true]];
  rows.forEach(([label, passed, full], i) => {
    const y = 0.62 + i * 0.36;
    box(LX, y, LW, 0.30, { fill: PANEL });
    circle(LX + 0.06, y + 0.04, 0.22, I_COL, "I", { size: 8.5 });
    text(label, LX + 0.36, y, LW - 0.40, 0.30, { fontSize: 8 });
    passed.forEach((k, j) => {
      for (let r = 0; r < 3; r++) {
        const x = CX[j] + CW / 2 - 0.27 + r * 0.19;
        circle(x, y + 0.07, 0.16, r < k ? I_COL : WHITE, undefined, { line: I_COL, lw: 1.0 });
      }
    });
    circle(FX + FW / 2 - 0.08, y + 0.07, 0.16, full ? I_COL : WHITE, undefined, { line: I_COL, lw: 1.0 });
  });
  // legend for the dots, and where the single-type cohorts sit
  circle(LX + 0.02, 1.43, 0.12, I_COL, undefined, { line: I_COL, lw: 1.0 });
  text("repeat passes", LX + 0.18, 1.41, 0.9, 0.16, { fontSize: 7.2 });
  circle(LX + 1.05, 1.43, 0.12, WHITE, undefined, { line: I_COL, lw: 1.0 });
  text("repeat fails", LX + 1.21, 1.41, 0.9, 0.16, { fontSize: 7.2 });
  box(CX[0] - 0.05, 1.42, 1.40, 0.36, { fill: WHITE, line: GREY, lw: 0.6, dash: "dash" });
  text("bladder (163) and breast\n(139) are this size", CX[0] - 0.05, 1.42, 1.40, 0.36, { align: "center", fontSize: 7.2, color: GREY, italic: true });
  pres.writeFile({ fileName: path.join(__dirname, "fig_events.pptx") }).then((f) => console.log("wrote", f));
}
