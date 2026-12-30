// Writes ta_deck.pptx from deck_spec.json (made by deck_spec.py). pptxgenjs from the scratchpad install:
//   NODE_PATH=<dir with node_modules> node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const spec = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_spec.json"), "utf8"));
const FONT = spec.font_pptx;
const INK = "1F2937", MUTED = "6B7280", ACCENT = "5B47C9", TINT = "ECEAFB", RULE = "D1D5DB";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Chasing the Edge: TA meeting, 29 December 2026";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

function textRuns(it) {
  const lines = it.text.split("\n");
  return lines.map((ln, i) => ({ text: ln, options: i < lines.length - 1 ? { breakLine: true } : {} }));
}

spec.slides.forEach((sl, n) => {
  const s = pres.addSlide();
  s.background = { color: "FFFFFF" };
  sl.items.forEach((it, k) => {
    const name = `s${n + 1}_${it.type}_${k}`;
    if (it.type === "text") {
      s.addText(textRuns(it), {
        x: it.x, y: it.y, w: it.w, h: it.h, fontFace: FONT, fontSize: it.size, bold: it.bold, italic: it.italic,
        color: it.color, align: it.align, valign: it.valign, margin: 0, lineSpacingMultiple: 1.0,
        isTextBox: true, objectName: name, fit: "none",
      });
    } else if (it.type === "rect") {
      s.addShape(it.radius > 0 ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE, {
        x: it.x, y: it.y, w: it.w, h: it.h, fill: { color: it.fill }, line: { color: it.fill, width: 0 },
        rectRadius: it.radius > 0 ? Math.min(0.5, it.radius / Math.min(it.w, it.h)) : undefined, objectName: name,
      });
    } else if (it.type === "ellipse") {
      s.addShape(pres.shapes.OVAL, { x: it.x, y: it.y, w: it.w, h: it.h, fill: { color: it.fill },
        line: { color: it.fill, width: 0 }, objectName: name });
    } else if (it.type === "image") {
      s.addImage({ path: it.path, x: it.x, y: it.y, w: it.w, h: it.h, objectName: name,
        altText: path.basename(it.path) });
    } else if (it.type === "table") {
      const thin = { type: "solid", pt: 0.75, color: RULE };
      const thick = { type: "solid", pt: 1.5, color: INK };
      const none = { type: "none" };
      const head = it.head.map((h, j) => ({
        text: h, options: { bold: true, color: MUTED, fontSize: it.head_size, align: j === 0 ? "left" : "center",
          valign: "middle", border: [none, none, thick, none], margin: [0, j === 0 ? 0.15 : 0.05, 0, j === 0 ? 0.15 : 0.05] },
      }));
      const body = it.rows.map((row, i) => {
        const three = row[1] === "3";
        const bottom = i === it.divider_after ? thick : thin;
        return row.map((v, j) => ({
          text: v, options: {
            bold: three, fontSize: it.size, color: j === 1 ? (three ? ACCENT : MUTED) : INK,
            fill: three ? { color: TINT } : undefined, align: j === 0 ? "left" : "center", valign: "middle",
            border: [none, none, bottom, none], margin: [0, j === 0 ? 0.15 : 0.05, 0, j === 0 ? 0.15 : 0.05],
          },
        }));
      });
      s.addTable([head, ...body], {
        x: it.x, y: it.y, w: it.colW.reduce((a, b) => a + b, 0), colW: it.colW,
        rowH: [it.headH, ...it.rows.map(() => it.rowH)], fontFace: FONT, objectName: name,
      });
    }
  });
  if (sl.notes) s.addNotes(sl.notes);
});

pres.writeFile({ fileName: path.join(__dirname, "ta_deck.pptx") }).then((f) => console.log("wrote " + f));
