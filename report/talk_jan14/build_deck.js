// Writes talk_jan14.pptx from talk_spec.json (made by deck_spec.py). Needs pptxgenjs on NODE_PATH:
//   NODE_PATH=<dir with node_modules> node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const spec = JSON.parse(fs.readFileSync(path.join(__dirname, "talk_spec.json"), "utf8"));
const FONT = spec.font_pptx;
const { INK, MUTED, ACCENT, TINT, RULE } = spec.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Chasing the Edge: final presentation, COMP550, January 2027";
pres.author = "Turan Berke Yakarer, Eren Acar Basaran";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

function lines(text) {
  const ls = text.split("\n");
  return ls.map((ln, i) => ({ text: ln, options: i < ls.length - 1 ? { breakLine: true } : {} }));
}

let section = null;
spec.slides.forEach((sl, n) => {
  if (sl.section !== section) {
    pres.addSection({ title: sl.section });
    section = sl.section;
  }
  const s = pres.addSlide({ sectionTitle: sl.section });
  s.background = { color: "FFFFFF" };
  sl.items.forEach((it, k) => {
    const name = `s${n + 1}_${it.type}_${k}`;
    if (it.type === "text") {
      s.addText(lines(it.text), {
        x: it.x, y: it.y, w: it.w, h: it.h, fontFace: FONT, fontSize: it.size, bold: it.bold, italic: it.italic,
        color: it.color, align: it.align, valign: it.valign, margin: 0, lineSpacingMultiple: 1.0,
        isTextBox: true, objectName: name, fit: "none",
      });
    } else if (it.type === "formula") {
      const runs = it.runs.map((r) => ({ text: r.text, options: {
        superscript: !!r.sup, subscript: !!r.sub, italic: !!r.italic } }));
      s.addText(runs, {
        x: it.x, y: it.y, w: it.w, h: it.h, fontFace: FONT, fontSize: it.size, color: it.color, align: it.align,
        valign: it.valign, margin: 0, isTextBox: true, objectName: name, fit: "none",
      });
    } else if (it.type === "rect") {
      const line = it.line ? { color: it.line, width: 1 } : { color: it.fill, width: 0 };
      s.addShape(it.radius > 0 ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE, {
        x: it.x, y: it.y, w: it.w, h: it.h, fill: { color: it.fill }, line,
        rectRadius: it.radius > 0 ? Math.min(0.5, it.radius / Math.min(it.w, it.h)) : undefined, objectName: name,
      });
    } else if (it.type === "ellipse") {
      s.addShape(pres.shapes.OVAL, { x: it.x, y: it.y, w: it.w, h: it.h, fill: { color: it.fill },
        line: { color: it.fill, width: 0 }, objectName: name });
    } else if (it.type === "line") {
      const x = Math.min(it.x1, it.x2), y = Math.min(it.y1, it.y2);
      const opts = { x, y, w: Math.max(Math.abs(it.x2 - it.x1), 0.001), h: Math.max(Math.abs(it.y2 - it.y1), 0.001),
        line: { color: it.color, width: it.width, endArrowType: it.arrow ? "triangle" : undefined },
        flipH: it.x2 < it.x1, flipV: it.y2 < it.y1, objectName: name };
      s.addShape(pres.shapes.LINE, opts);
    } else if (it.type === "image") {
      s.addImage({ path: it.path, x: it.x, y: it.y, w: it.w, h: it.h, objectName: name,
        altText: path.basename(it.path) });
    } else if (it.type === "table") {
      const thin = { type: "solid", pt: 0.75, color: RULE };
      const thick = { type: "solid", pt: 1.5, color: INK };
      const none = { type: "none" };
      const pad = (j) => [0, j === 0 ? 0.1 : 0.03, 0, j === 0 ? 0.1 : 0.03];
      const head = it.head.map((h, j) => ({
        text: h, options: { bold: true, color: MUTED, fontSize: it.head_size, align: j === 0 ? "left" : "center",
          valign: "middle", border: [none, none, thick, none], margin: pad(j) },
      }));
      const body = it.rows.map((row, i) => {
        const hl = it.hl.includes(i);
        const bottom = i === it.divider_after ? thick : thin;
        return row.map((v, j) => {
          const colHl = it.hl_col !== undefined && it.hl_col !== null && it.hl_col === j;
          const bold = hl || colHl;
          return { text: v, options: {
            bold, fontSize: it.size, color: bold && j > 0 ? ACCENT : INK,
            fill: (hl || colHl) ? { color: TINT } : undefined, align: j === 0 ? "left" : "center",
            valign: "middle", border: [none, none, bottom, none], margin: pad(j),
          } };
        });
      });
      s.addTable([head, ...body], {
        x: it.x, y: it.y, w: it.colW.reduce((a, b) => a + b, 0), colW: it.colW,
        rowH: [it.headH, ...it.rows.map(() => it.rowH)], fontFace: FONT, objectName: name,
      });
    }
  });
  if (sl.number) {
    s.slideNumber = { x: spec.W - 1.1, y: spec.H - 0.43, w: 0.6, h: 0.3, fontFace: FONT, fontSize: 12, color: sl.dark ? "C7C2F5" : MUTED,
      align: "right" };
  }
  if (sl.notes) s.addNotes(sl.notes);
});

pres.writeFile({ fileName: path.join(__dirname, "talk_jan14.pptx") }).then((f) => console.log("wrote " + f));
