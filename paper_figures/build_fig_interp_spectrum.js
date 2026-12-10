// Interpretability spectrum (Methods overview): a deep network (cannot be read), our model in the
// middle (deep summary per tissue type, one readable weight per tissue type), a logistic regression
// (one readable coefficient per variable). Same style, palette and print scale as Fig. 1.
// Build: node build_fig_interp_spectrum.js  ->  fig_interp_spectrum.pptx ; export with export.ps1
const path = require("path");
const pptxgen = require("pptxgenjs");

const A = (f) => path.join(__dirname, "assets", f);
const NAVY = "1F2A5C", CARD = "E8EDF6", PANEL = "F4F6FA", EDGE = "CDD4E2", GREY = "6B7280", INK = "222222";
const I_COL = "B9770E", WHITE = "FFFFFF", NODE = "5B6A8F", WIRE = "C4CBDA";
const FONT = "Calibri";

const pres = new pptxgen();
pres.defineLayout({ name: "SPECTRUM", width: 7.0, height: 2.28 });
pres.layout = "SPECTRUM";
pres.title = "Interpretability spectrum";
const s = pres.addSlide();
s.background = { color: WHITE };

// ---------- helpers (as in build_fig1.js) ----------
function text(t, x, y, w, h, o = {}) {
  s.addText(t, { x, y, w, h, fontFace: FONT, fontSize: 7.6, color: INK, margin: 0, valign: "middle",
    isTextBox: true, ...o });
}
function box(x, y, w, h, o = {}) {
  s.addShape(o.round === false ? pres.ShapeType.rect : pres.ShapeType.roundRect,
    { x, y, w, h, rectRadius: o.radius ?? 0.06, fill: { color: o.fill ?? CARD },
      line: { color: o.line ?? (o.fill ?? CARD), width: o.lw ?? 0.5 } });
}
function circle(x, y, d, fill, label, o = {}) {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color: fill }, line: { color: o.line ?? fill, width: 0.5 } });
  if (label !== undefined) text(label, x, y, d, d, { align: "center", color: o.color ?? WHITE, bold: o.bold ?? true,
    fontSize: o.size ?? 7.6 });
}
function hline(x1, x2, y, color, o = {}) {
  s.addShape(pres.ShapeType.line, { x: x1, y, w: x2 - x1, h: 0,
    line: { color, width: o.lw ?? 1.0, endArrowType: o.arrow ? "triangle" : undefined } });
}
function vline(x, y1, y2, color, o = {}) {
  s.addShape(pres.ShapeType.line, { x, y: y1, w: 0, h: y2 - y1, line: { color, width: o.lw ?? 1.0 } });
}
function seg(x1, y1, x2, y2, color, o = {}) { // free segment, left-to-right
  s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipV: (y2 < y1) !== (x2 < x1), line: { color, width: o.lw ?? 0.6 } });
}
function arrowRight(x1, x2, y) { hline(x1, x2, y, NAVY, { arrow: true, lw: 1.0 }); }
function subLabel(sym, sub, x, y, d, o = {}) { // a symbol with a subscript, centred in a d x d square
  s.addText([{ text: sym, options: {} }, { text: sub, options: { subscript: true } }],
    { x, y, w: d, h: d, fontFace: FONT, fontSize: o.size ?? 7.2, bold: true, color: o.color ?? WHITE, align: "center",
      margin: 0, valign: "middle", isTextBox: true });
}
function riskBox(x, y, w) {
  box(x, y - 0.15, w, 0.30, { fill: CARD, line: NAVY, lw: 0.75 });
  text("Risk\nscore", x, y - 0.15, w, 0.30, { align: "center", bold: true, fontSize: 7.2, color: NAVY });
}
function panel(x, w, title, sub, o = {}) {
  box(x, PY, w, PH, { fill: PANEL, line: o.line ?? EDGE, lw: o.lw ?? 0.75, radius: 0.08 });
  text(title, x + 0.12, PY + 0.07, w - 0.24, 0.22, { fontSize: 10.5, bold: true, color: NAVY });
  text(sub, x + 0.12, PY + 0.29, w - 0.24, 0.16, { fontSize: 7.6, italic: true, color: GREY });
}

// colour along the spectrum: light grey (cannot be read) to gold (read directly), by x position
const BAND_X0 = 0.10, BAND_X1 = 6.72;
function shade(x) {
  const t = Math.min(1, Math.max(0, (x - BAND_X0) / (BAND_X1 - BAND_X0)));
  const a = [0xC4, 0xCB, 0xDA], b = [0xB9, 0x77, 0x0E];
  return a.map((v, i) => Math.round(v + (b[i] - v) * t).toString(16).padStart(2, "0")).join("").toUpperCase();
}

const DY = 0.36;                          // everything in the panels sits below the spectrum band
const PY = 0.08 + DY, PH = 1.77;         // panel top and height
const rowY = [0.66, 0.88, 1.10, 1.32].map((y) => y + DY);  // four input rows, each 0.18 high
const MID = 1.08 + DY;                    // vertical centre of the rows
const ANN = 1.53 + DY;                    // annotation line under the diagrams
const SIG = 0.26;                         // diameter of the sum circle

// ---------- left: deep network ----------
panel(0.10, 1.65, "Deep network", "Image in, risk out", { line: shade(0.925), lw: 1.0 });
s.addImage({ path: A("he_slide_clean.jpg"), x: 0.17, y: MID - 0.143, w: 0.42, h: 0.285 });
arrowRight(0.61, 0.69, MID);
const colX = [0.73, 0.88, 1.03, 1.18], nodeY = [0.72, 0.90, 1.08, 1.26, 1.44].map((y) => y + DY), ND = 0.08;
for (let c = 0; c < colX.length - 1; c++)
  for (const y1 of nodeY) for (const y2 of nodeY)
    seg(colX[c] + ND / 2, y1, colX[c + 1] + ND / 2, y2, WIRE, { lw: 0.35 });
for (const x of colX) for (const y of nodeY) circle(x, y - ND / 2, ND, NODE);
arrowRight(1.28, 1.36, MID);
riskBox(1.38, MID, 0.30);
text("millions of learned\nnumbers, none readable", 0.45, ANN, 1.10, 0.26, { align: "center", fontSize: 7.2, italic: true, color: GREY });

// ---------- middle: our model ----------
panel(1.85, 3.20, "Our model", "One weight per tissue type", { line: shade(3.45), lw: 1.5 });
s.addImage({ path: A("he_slide_clean.jpg"), x: 1.92, y: MID - 0.15, w: 0.44, h: 0.30 });
arrowRight(2.38, 2.49, MID);
vline(2.50, rowY[0] + 0.09, rowY[3] + 0.09, NAVY, { lw: 0.75 });
const tissues = ["Tumour", "Stroma", "Immune", "… other types"];
const wSub = ["1", "2", "3", "R"];
const sigX = 4.30;
rowY.forEach((y, i) => {
  const yc = y + 0.09;
  hline(2.50, 2.55, yc, NAVY, { lw: 0.75 });
  box(2.55, y, 0.68, 0.18, { fill: CARD });
  text(tissues[i], 2.55, y, 0.68, 0.18, { align: "center", fontSize: 7.2 });
  hline(3.24, 3.35, yc, NAVY, { arrow: true, lw: 0.75 });
  box(3.36, y, 0.50, 0.18, { fill: NAVY, line: NAVY });
  text("encoder", 3.36, y, 0.50, 0.18, { align: "center", fontSize: 7.2, color: WHITE });
  hline(3.87, 3.94, yc, GREY, { lw: 0.6 });
  circle(3.94, yc - 0.095, 0.19, I_COL);
  subLabel("w", wSub[i], 3.94, yc - 0.095, 0.19);
  seg(4.13, yc, sigX, MID, GREY);
});
circle(sigX, MID - SIG / 2, SIG, NAVY, "Σ", { size: 10 });
arrowRight(sigX + SIG + 0.02, 4.66, MID);
riskBox(4.68, MID, 0.30);
text("deep summary,\ncannot be read", 3.20, ANN, 0.78, 0.26, { align: "center", fontSize: 7.2, italic: true, color: GREY });
text("weights, read like\ncoefficients", 4.01, ANN, 0.95, 0.26, { align: "left", fontSize: 7.2, bold: true, color: I_COL });

// ---------- right: logistic regression ----------
panel(5.15, 1.75, "Logistic regression", "One coefficient per variable", { line: shade(6.025), lw: 1.0 });
const vars = ["Tumour size", "Metastasis", "Lymph nodes", "Age"];
const bSub = ["1", "2", "3", "4"];
const sigR = 6.20;
rowY.forEach((y, i) => {
  const yc = y + 0.09;
  box(5.22, y, 0.62, 0.18, { fill: CARD });
  text(vars[i], 5.22, y, 0.62, 0.18, { align: "center", fontSize: 7.2 });
  hline(5.85, 5.90, yc, GREY, { lw: 0.6 });
  circle(5.90, yc - 0.095, 0.19, I_COL);
  subLabel("β", bSub[i], 5.90, yc - 0.095, 0.19);
  seg(6.09, yc, sigR, MID, GREY);
});
circle(sigR, MID - SIG / 2, SIG, NAVY, "Σ", { size: 10 });
arrowRight(sigR + SIG + 0.02, 6.55, MID);
riskBox(6.57, MID, 0.28);
text("readable\ncoefficients", 5.70, ANN, 0.60, 0.26, { align: "center", fontSize: 7.2, bold: true, color: I_COL });

// ---------- the spectrum: one band across the top, each model pointing to its place ----------
const BY = 0.08, BH = 0.22, STEPS = 66, SW = (BAND_X1 - BAND_X0) / STEPS;
for (let k = 0; k < STEPS; k++) {
  const x = BAND_X0 + k * SW;
  s.addShape(pres.ShapeType.rect, { x, y: BY, w: SW + 0.005, h: BH, fill: { color: shade(x + SW / 2) },
    line: { color: shade(x + SW / 2), width: 0 } });
}
s.addShape(pres.ShapeType.triangle, { x: 6.67, y: BY + BH / 2 - 0.09, w: 0.30, h: 0.18, rotate: 90,
  fill: { color: I_COL }, line: { color: I_COL, width: 0 } });
text("Cannot be read", 0.18, BY, 1.6, BH, { fontSize: 7.6, bold: true, italic: true, color: NAVY });
text("Interpretability", 2.45, BY, 2.0, BH, { align: "center", fontSize: 8.5, bold: true, color: NAVY });
text("Read directly", 5.00, BY, 1.62, BH, { align: "right", fontSize: 7.6, bold: true, italic: true, color: WHITE });
[0.925, 3.45, 6.025].forEach((cx) => {      // a pointer from the band down to each panel
  s.addShape(pres.ShapeType.triangle, { x: cx - 0.09, y: BY + BH + 0.02, w: 0.18, h: 0.11, rotate: 180,
    fill: { color: shade(cx) }, line: { color: shade(cx), width: 0 } });
});

pres.writeFile({ fileName: path.join(__dirname, "fig_interp_spectrum.pptx") }).then((f) => console.log("wrote", f));
