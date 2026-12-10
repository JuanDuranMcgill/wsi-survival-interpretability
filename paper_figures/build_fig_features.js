// Methods figure for check E: the five feature families, each with a real example from one TCGA bladder slide,
// and how check E uses them. Images come from make_feature_assets.py. Same style and print scale as Fig. 1.
// Build: node build_fig_features.js -> fig_features.pptx ; export with export.ps1
const path = require("path");
const pptxgen = require("pptxgenjs");

const NAVY = "1F2A5C", CARD = "E8EDF6", PANEL = "F4F6FA", EDGE = "CDD4E2", GREY = "6B7280", INK = "222222";
const E_COL = "6C3483", WHITE = "FFFFFF";
const FONT = "Calibri";
const A = (f) => path.join(__dirname, "assets", f);

const pres = new pptxgen();
pres.defineLayout({ name: "FEAT", width: 7.0, height: 3.98 });
pres.layout = "FEAT";
const s = pres.addSlide();
s.background = { color: WHITE };
const text = (t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, fontFace: FONT, fontSize: 7.6, color: INK, margin: 0,
  valign: "middle", isTextBox: true, ...o });
const box = (x, y, w, h, o = {}) => s.addShape(o.round === false ? pres.ShapeType.rect : pres.ShapeType.roundRect,
  { x, y, w, h, rectRadius: o.radius ?? 0.05, fill: { color: o.fill ?? CARD },
    line: { color: o.line ?? (o.fill ?? CARD), width: o.lw ?? 0.5, dashType: o.dash ?? "solid" } });
const dot = (x, y, c) => s.addShape(pres.ShapeType.ellipse, { x, y, w: 0.07, h: 0.07, fill: { color: c }, line: { color: c, width: 0 } });
const arrow = (x1, x2, y) => s.addShape(pres.ShapeType.line, { x: x1, y, w: x2 - x1, h: 0,
  line: { color: E_COL, width: 1.0, endArrowType: "triangle" } });

// ---------------- the five families
const X0 = 0.10, CW = 1.30, GAP = 0.075, TOP = 0.30, CH = 2.46;
const cx = (i) => X0 + i * (CW + GAP);
box(cx(0), 0.05, CW, 0.19, { fill: "EDEFF3" });
text("Texture (Studies 1 and 2)", cx(0), 0.05, CW, 0.19, { align: "center", bold: true, color: NAVY, fontSize: 7.6 });
box(cx(1), 0.05, cx(4) + CW - cx(1), 0.19, { fill: "EDEFF3" });
text("Biomarkers a pathologist can read (Study 2)", cx(1), 0.05, cx(4) + CW - cx(1), 0.19,
  { align: "center", bold: true, color: NAVY, fontSize: 7.6 });

const fams = [
  { name: "Texture", tool: "PyRadiomics", n: "hundreds of features",
    ex: ["mean eosin intensity", "spread of haematoxylin", "texture contrast"],
    img: (x, y) => {
      s.addImage({ path: A("feat_he.png"), x, y, w: 0.72, h: 0.72 });
      s.addImage({ path: A("feat_h.png"), x: x + 0.78, y, w: 0.34, h: 0.34 });
      s.addImage({ path: A("feat_e.png"), x: x + 0.78, y: y + 0.38, w: 0.34, h: 0.34 });
      text("H&E tile and its two stain channels", x, y + 0.80, 1.14, 0.24,
        { fontSize: 6.8, italic: true, color: GREY, valign: "top" });
    } },
  { name: "Tissue arrangement", tool: "our tissue map", n: "23 features",
    ex: ["share of immune tissue", "immune next to stroma", "largest tumour piece"],
    img: (x, y) => {
      s.addImage({ path: A("feat_tissue.png"), x, y, w: 1.14, h: 1.14 * 543 / 700 });
      const L = [["B03A2E", "tumour"], ["F1B5C6", "stroma"], ["6C3483", "immune"], ["F7DC6F", "fat"]];
      L.forEach(([c, t], k) => { dot(x + (k % 2) * 0.58, y + 0.93 + Math.floor(k / 2) * 0.11, c);
        text(t, x + 0.09 + (k % 2) * 0.58, y + 0.905 + Math.floor(k / 2) * 0.11, 0.48, 0.11, { fontSize: 6.5 }); });
    } },
  { name: "Cell counts", tool: "HoVer-Net", n: "10 features",
    ex: ["immune cells in tumour", "tumour cell density", "tumour nucleus size"],
    img: (x, y) => {
      s.addImage({ path: A("feat_hovernet.png"), x: x + 0.12, y, w: 0.90, h: 0.90 });
      const L = [["B03A2E", "tumour"], ["6C3483", "immune"], ["1F618D", "connective"], ["229954", "epithelial"]];
      L.forEach(([c, t], k) => { dot(x + (k % 2) * 0.58, y + 0.93 + Math.floor(k / 2) * 0.11, c);
        text(t, x + 0.09 + (k % 2) * 0.58, y + 0.905 + Math.floor(k / 2) * 0.11, 0.48, 0.11, { fontSize: 6.5 }); });
    } },
  { name: "Cell features", tool: "HistoPLUS", n: "17 features",
    ex: ["lymphocytes in stroma", "macrophages in tumour", "mitoses per cancer cell"],
    img: (x, y) => {
      s.addImage({ path: A("feat_histoplus.png"), x: x + 0.12, y, w: 0.90, h: 0.90 });
      const L = [["B03A2E", "cancer"], ["6C3483", "lymphocyte"], ["F4D03F", "macrophage"], ["1F618D", "fibroblast"]];
      L.forEach(([c, t], k) => { dot(x + (k % 2) * 0.58, y + 0.93 + Math.floor(k / 2) * 0.11, c);
        text(t, x + 0.09 + (k % 2) * 0.58, y + 0.905 + Math.floor(k / 2) * 0.11, 0.48, 0.11, { fontSize: 6.5 }); });
    } },
  { name: "Public atlas", tool: "HistoAtlas", n: "37 features",
    ex: ["lymphocytes in tumour", "tumour to lymphocyte distance"],
    img: (x, y) => {
      box(x + 0.12, y + 0.08, 0.90, 0.78, { fill: WHITE, line: EDGE, lw: 0.6, radius: 0.03 });
      box(x + 0.12, y + 0.08, 0.90, 0.14, { fill: CARD, round: false });
      for (let r = 0; r < 5; r++) s.addShape(pres.ShapeType.line, { x: x + 0.12, y: y + 0.22 + r * 0.128, w: 0.90, h: 0,
        line: { color: EDGE, width: 0.5 } });
      text("one row per TCGA slide", x, y + 0.90, 1.14, 0.14, { align: "center", fontSize: 6.8, italic: true, color: GREY });
    } },
];
fams.forEach((f, i) => {
  const x = cx(i);
  box(x, TOP, CW, CH, { fill: PANEL, line: EDGE, lw: 0.6, radius: 0.06 });
  text(f.name, x + 0.08, TOP + 0.05, CW - 0.16, 0.17, { bold: true, color: NAVY, fontSize: 8.5 });
  text(f.tool, x + 0.08, TOP + 0.21, CW - 0.16, 0.13, { italic: true, color: GREY, fontSize: 7.2 });
  f.img(x + 0.08, TOP + 0.40);
  text("Examples", x + 0.08, TOP + 1.66, CW - 0.16, 0.12, { bold: true, color: E_COL, fontSize: 7 });
  text(f.ex.map((e) => ({ text: e, options: { bullet: { indent: 7 }, breakLine: true } })), x + 0.08, TOP + 1.80,
    CW - 0.12, 0.44, { fontSize: 6.9, valign: "top", paraSpaceAfter: 1 });
  text(f.n, x + 0.08, TOP + CH - 0.17, CW - 0.16, 0.13, { fontSize: 7, color: GREY, align: "right" });
});

// ---------------- how check E uses each family
const BY = TOP + CH + 0.14;
text("How check E uses each family", X0, BY, 3, 0.18, { bold: true, color: NAVY, fontSize: 9 });
const lane = (x, y, title, steps) => {
  text(title, x, y, 3.3, 0.16, { bold: true, color: E_COL, fontSize: 7.8 });
  let xx = x;
  steps.forEach((st, k) => {
    box(xx, y + 0.22, st.w, 0.44, { fill: WHITE, line: E_COL, lw: 0.75 });
    text(st.t, xx + 0.04, y + 0.22, st.w - 0.08, 0.44, { align: "center", fontSize: 7.2 });
    if (k < steps.length - 1) arrow(xx + st.w + 0.02, xx + st.w + 0.13, y + 0.44);
    xx += st.w + 0.15;
  });
};
lane(X0, BY + 0.22, "1   Is each feature linked to outcome?", [
  { t: "one feature, all patients", w: 0.80 }, { t: "Cox model within cancer type", w: 0.86 },
  { t: "corrected for multiple testing", w: 0.92 }]);
lane(3.62, BY + 0.22, "2   Does the family explain the risk score?", [
  { t: "all features of a family", w: 0.80 }, { t: "random forest learns the risk score", w: 0.98 },
  { t: "feature ranking; R² against shuffled scores", w: 1.12 }]);

pres.writeFile({ fileName: path.join(__dirname, "fig_features.pptx") }).then((f) => console.log("wrote", f));
