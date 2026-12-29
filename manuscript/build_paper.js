/**
 * Render manuscript/manuscript.md into a submission-ready .docx.
 *
 * The manuscript is the source of truth: it is written in a small subset of
 * markdown, citations are `[@key]` into manuscript/references.json, figures are
 * `![Figure 1 | caption](figures/figure1.png)` and tables are
 * `[TABLE:table1 | caption]` against manuscript/tables/*.csv.  Nothing is typed
 * into this file, so a number in the document cannot disagree with a number in
 * the analysis.
 *
 * Only the newline-delimited subset the manuscript actually uses is supported:
 * headings, paragraphs, bullet lists, *italic*, `code`, figure and table
 * blocks, and display equations (a line written as $$...$$, centred).
 *
 *   node manuscript/build_paper.js
 */

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ImageRun, BorderStyle,
  TableLayoutType, PageBreak, PageOrientation,
} = require("docx");

const HERE = __dirname;
const FONT = "Times New Roman";
const INK = "000000";

/**
 * Resolve a path from the manuscript against this directory, refusing anything
 * that escapes it.
 *
 * The figure and table paths come from `manuscript.md` -- image targets and
 * `[TABLE:...]` names -- so they are authored in this repository and normally
 * benign. Resolving and re-checking them costs nothing and means a `../` in
 * either cannot make the build read a file from outside the manuscript
 * directory, whether that comes from a bad edit or from a document contributed
 * by someone else. Path traversal is cheap to prevent and awkward to notice
 * afterwards, so it is prevented rather than assumed away.
 */
function manuscriptPath(...segments) {
  const full = path.resolve(HERE, ...segments);
  const root = path.resolve(HERE);
  if (full !== root && !full.startsWith(root + path.sep)) {
    throw new Error(
      `path escapes the manuscript directory: ${segments.join("/")}`);
  }
  return full;
}

const source = fs.readFileSync(manuscriptPath("manuscript.md"), "utf8");
const references = JSON.parse(
  fs.readFileSync(path.join(HERE, "references.json"), "utf8"));

// ---------------------------------------------------------------- citations
// Numbered by first appearance, which is what the manuscript's prose assumes.
const order = [];
function citeNumber(key) {
  let index = order.indexOf(key);
  if (index === -1) {
    const known = references.some((entry) => entry.key === key);
    if (!known) throw new Error(`citation [@${key}] is not in references.json`);
    order.push(key);
    index = order.length - 1;
  }
  return index + 1;
}

/** Replace every [@key] / [@a; @b] run with its number(s). */
function resolveCitations(text) {
  return text.replace(/\[@([^\]]+)\]/g, (_, group) => {
    const keys = group.split(";").map((k) => k.trim().replace(/^@/, ""));
    return `[${keys.map(citeNumber).join(", ")}]`;
  });
}

// ---------------------------------------------------------------- primitives
const text = (value, opts = {}) => new TextRun({
  text: String(value),
  font: opts.font || FONT,
  size: opts.size || 22,          // half-points: 11 pt body
  bold: opts.bold || false,
  italics: opts.italics || false,
  color: INK,
  superScript: opts.superScript || false,
});

const para = (children, opts = {}) => new Paragraph({
  children: Array.isArray(children) ? children : [children],
  spacing: { before: opts.before ?? 0, after: opts.after ?? 140, line: 360 },
  alignment: opts.alignment,
  indent: opts.indent,
  // Keep the full caption with the table's first row, even when the caption
  // wraps to several lines at the foot of a page.
  keepNext: opts.keepNext || false,
  keepLines: opts.keepLines || false,
  pageBreakBefore: opts.pageBreakBefore || false,
});

function heading(value, level, opts = {}) {
  const sizes = { 1: 30, 2: 26, 3: 23 };
  return new Paragraph({
    children: [text(value, { size: sizes[level], bold: true })],
    heading: level === 1 ? HeadingLevel.HEADING_1
      : level === 2 ? HeadingLevel.HEADING_2 : HeadingLevel.HEADING_3,
    spacing: { before: level === 1 ? 320 : 260, after: 120 },
    keepNext: true,
    pageBreakBefore: opts.pageBreakBefore || false,
  });
}

/** *italic* and `code` runs inside a paragraph, optionally at a fixed size. */
function inline(value, size) {
  const runs = [];
  const options = (extra) => (size ? { ...extra, size } : extra);
  const pattern = /`([^`]+)`|\*([^*]+)\*/g;
  let cursor = 0;
  for (const match of value.matchAll(pattern)) {
    if (match.index > cursor) {
      runs.push(text(value.slice(cursor, match.index), options({})));
    }
    if (match[1] !== undefined) {
      // file paths and identifiers render in Consolas; the run is pure Latin so
      // a single font string is enough
      runs.push(text(match[1], options({ font: "Consolas" })));
    } else {
      runs.push(text(match[2], options({ italics: true })));
    }
    cursor = match.index + match[0].length;
  }
  if (cursor < value.length) runs.push(text(value.slice(cursor), options({})));
  return runs;
}

// ---------------------------------------------------------------- tables
function csv(name) {
  const raw = fs.readFileSync(
    manuscriptPath("tables", `${name}.csv`), "utf8");
  const lines = raw.trim().split("\n");
  return lines.map((line) => {
    const cells = [];
    let cell = "", quoted = false;
    for (let i = 0; i < line.length; i += 1) {
      const character = line[i];
      if (character === '"') { quoted = !quoted; continue; }
      if (character === "," && !quoted) { cells.push(cell); cell = ""; continue; }
      cell += character;
    }
    cells.push(cell);
    return cells;
  });
}

/**
 * One CSV as a Word table.
 *
 * Column widths come from what each column has to hold on one line: every word
 * of its header, and every number or short token of its body.  A column never
 * gets less than that.  The width left over is shared out in proportion to how
 * much more each column would need to hold its longest cell on one line, so a
 * long label wraps over few lines and a number never wraps at all.
 *
 * Equal widths -- and the earlier rule, proportional to the longest cell -- put
 * a nine-column table at about 0.7 inches a column, narrower than the word
 * "numerator".  WPS then breaks the word in the middle ("numer/ator"), and in
 * an eighteen-column table it breaks the numbers too: 0.556 printed as 0.55
 * over 6, which reads as two columns.  Three settings are tried in order until
 * every header word and number fits: 8.5 pt, 8 pt, and a landscape page with
 * 14 000 dxa of text instead of 9 500.  Only the two eighteen-column tables
 * need the third.
 *
 * Cells keep 70 dxa either side rather than Word's default 108: in a
 * nine-column table the default spends a fifth of the width on margins.
 *
 * Widths are measured with the advance widths of Times New Roman, so a word of
 * wide letters is not sized like one of narrow ones.
 */
const TABLE_SETTINGS = [
  { size: 17, total: 9500, landscape: false },    // 8.5 pt
  { size: 16, total: 9500, landscape: false },    // 8 pt
  { size: 16, total: 14000, landscape: true },
];
const CELL_PAD = 140;

// Times New Roman advance widths, per mille of the em; digits are 500 in both.
const ADVANCE = {
  regular: {
    a: 444, b: 500, c: 444, d: 500, e: 444, f: 333, g: 500, h: 500, i: 278, j: 278,
    k: 500, l: 278, m: 778, n: 500, o: 500, p: 500, q: 500, r: 333, s: 389, t: 278,
    u: 500, v: 500, w: 722, x: 500, y: 500, z: 444,
    A: 722, B: 667, C: 704, D: 722, E: 611, F: 556, G: 778, H: 722, I: 333, J: 389,
    K: 722, L: 611, M: 889, N: 722, O: 722, P: 556, Q: 722, R: 667, S: 556, T: 611,
    U: 722, V: 722, W: 944, X: 722, Y: 722, Z: 611,
  },
  bold: {
    a: 500, b: 556, c: 444, d: 556, e: 444, f: 333, g: 500, h: 556, i: 278, j: 278,
    k: 556, l: 278, m: 833, n: 556, o: 500, p: 556, q: 556, r: 444, s: 389, t: 333,
    u: 556, v: 500, w: 722, x: 500, y: 500, z: 444,
    A: 722, B: 667, C: 722, D: 722, E: 667, F: 611, G: 778, H: 778, I: 389, J: 500,
    K: 667, L: 667, M: 944, N: 722, O: 778, P: 611, Q: 778, R: 722, S: 556, T: 667,
    U: 722, V: 722, W: 944, X: 722, Y: 722, Z: 611,
  },
};
// the same in both weights, to within a few units
const PUNCTUATION = {
  "-": 333, "\u2212": 564, ".": 250, ",": 250, ":": 278, ";": 278, "(": 333, ")": 333,
  "/": 278, "_": 500, "'": 333, "%": 1000, "=": 564, "+": 564, "<": 584, ">": 584,
  "*": 389, '"': 408, "?": 444, "!": 333, "#": 500, "&": 778, "~": 520, "^": 500,
};

/** The printed form of a cell: a hyphen before a digit is the prose's minus. */
const shown = (value) => value.trim().replace(/^-(?=\d)/, "\u2212");

/** The strings a cell may break into: at whitespace, and after a hyphen that joins two words. */
function segments(value) {
  return value.split(/\s+|(?<=[A-Za-z]-)(?=[A-Za-z])/).filter(Boolean);
}

/**
 * Whether a column has to hold a string on one line.  Everything of up to
 * fourteen characters does, and so does an identifier of up to eighteen -- a
 * name such as `pseudocount_half`, which a cell would otherwise break in the
 * middle of a word.  A longer token is left to break where the renderer
 * chooses.  A zero-width space after each underscore was tried as a gentler
 * way to let an identifier break, and withdrawn: WPS, which renders the
 * committed PDF, stretches a line at every zero-width space it holds, even a
 * left-aligned one.
 */
const mustHold = (piece) => piece.length <= 14 || (piece.includes("_") && piece.length <= 18);

/** Width of a string in dxa at `halfPoints` half-points. */
function widthOf(value, halfPoints, bold) {
  const table = bold ? ADVANCE.bold : ADVANCE.regular;
  let em = 0;
  for (const character of value) em += table[character] ?? PUNCTUATION[character] ?? 550;
  return (em * (halfPoints / 2) * 20) / 1000;
}

/**
 * Column widths under one setting.  `fits` is false when the header words and
 * numbers cannot all be held on one line; the widths are then the same minima
 * scaled to the page, which is the best a setting can do.
 */
function widthsFor(rows, setting) {
  const columns = rows[0].length;
  const { size, total } = setting;
  const pad = CELL_PAD;
  const mins = [], rooms = [];
  for (let c = 0; c < columns; c += 1) {
    let need = 0, longest = 0;
    for (const piece of segments(shown(rows[0][c] || ""))) {
      need = Math.max(need, widthOf(piece, size, true));
    }
    for (const row of rows.slice(1)) {
      const value = shown(row[c] || "");
      longest = Math.max(longest, widthOf(value, size, false));
      for (const piece of segments(value)) {
        if (mustHold(piece)) need = Math.max(need, widthOf(piece, size, false));
      }
    }
    mins.push(Math.ceil(need) + pad);
    rooms.push(Math.max(0, Math.ceil(longest) - Math.ceil(need)));
  }
  let spare = total - mins.reduce((a, b) => a + b, 0);
  if (spare < 0) {
    const scale = total / mins.reduce((a, b) => a + b, 0);
    const widths = mins.map((w) => Math.floor(w * scale));
    widths[widths.length - 1] += total - widths.reduce((a, b) => a + b, 0);
    return { widths, fits: false };
  }
  // every column grows in proportion to its room until it holds its longest
  // cell on one line; what is left once all do is spread evenly
  const widths = mins.slice();
  let open = rooms.reduce((a, b) => a + b, 0);
  while (spare >= 1 && open >= 1) {
    let granted = 0;
    for (let c = 0; c < columns; c += 1) {
      const take = rooms[c] * Math.min(1, spare / open);
      widths[c] += take; rooms[c] -= take; granted += take;
    }
    spare -= granted;
    open = rooms.reduce((a, b) => a + b, 0);
  }
  if (spare > 0) for (let c = 0; c < columns; c += 1) widths[c] += spare / columns;
  const out = widths.map((w) => Math.floor(w));
  // the rounding goes to the widest column, where one dxa is least visible
  out[out.indexOf(Math.max(...out))] += total - out.reduce((a, b) => a + b, 0);
  return { widths: out, fits: true };
}

function table(name) {
  const rows = csv(name);
  // the first setting in which every header word and number fits on one line,
  // or the last one if none does
  let setting = TABLE_SETTINGS[0];
  let trial = widthsFor(rows, setting);
  for (const candidate of TABLE_SETTINGS.slice(1)) {
    if (trial.fits) break;
    setting = candidate;
    trial = widthsFor(rows, candidate);
  }
  const { fits, widths } = trial;
  const { size, total, landscape } = setting;
  console.log(`  ${name}: ${size / 2} pt${landscape ? ", landscape page" : ""}`
              + `${fits ? "" : " -- NOT ONE LINE: no setting holds every header word; widths scaled"}`);

  const cell = (value, width, opts = {}) => new TableCell({
    children: [new Paragraph({
      // the CSV keeps an ASCII hyphen so that every cell stays machine-readable;
      // the printed document uses the minus the prose uses
      children: [text(shown(value), { size: opts.size || 17, bold: opts.bold })],
      spacing: { before: 30, after: 30 },
      // a label that wraps must not be stretched to the cell width, which is
      // what the body's justified alignment does to it
      alignment: AlignmentType.LEFT,
    })],
    width: { size: width, type: WidthType.DXA },
    shading: opts.shade ? { type: "clear", fill: "F2F4F8", color: "auto" } : undefined,
  });
  const body = rows.map((row, index) => new TableRow({
    children: row.map((value, c) => cell(value, widths[c],
                                         { bold: index === 0, shade: index === 0, size })),
    // several supplementary tables run over more than one page; without this
    // the continuation page began with bare numbers under no column heading
    tableHeader: index === 0,
  }));
  const node = new Table({
    rows: body,
    columnWidths: widths,
    width: { size: total, type: WidthType.DXA },
    layout: TableLayoutType.FIXED,
    cellMargin: { marginUnitType: WidthType.DXA, left: CELL_PAD / 2, right: CELL_PAD / 2 },
    borders: {
      top: { style: BorderStyle.SINGLE, size: 4, color: "999999" },
      bottom: { style: BorderStyle.SINGLE, size: 4, color: "999999" },
      left: { style: BorderStyle.NONE, size: 0, color: "auto" },
      right: { style: BorderStyle.NONE, size: 0, color: "auto" },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: "DDDDDD" },
      insideVertical: { style: BorderStyle.NONE, size: 0, color: "auto" },
    },
  });
  return { node, landscape };
}

function figure(file, label, caption) {
  const full = manuscriptPath(file);
  if (!fs.existsSync(full)) throw new Error(`missing figure: ${full}`);
  const buffer = fs.readFileSync(full);
  const width = buffer.readUInt32BE(16);
  const height = buffer.readUInt32BE(20);
  const targetWidth = 6.3 * 72;
  return [
    new Paragraph({
      children: [new ImageRun({
        type: "png", data: buffer,
        transformation: {
          width: Math.round(targetWidth),
          height: Math.round(targetWidth * (height / width)),
        },
      })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 160, after: 80 },
      keepNext: true,
    }),
    // Label and caption are built as separate runs: feeding "**Figure 1**" to
    // the italic parser leaves a stray asterisk, because the regex finds the
    // second asterisk first.
    new Paragraph({
      children: [text(`${label}. `, { size: 18, bold: true }),
        ...inline(caption, 18)],
      alignment: AlignmentType.CENTER,
      spacing: { after: 240 },
      keepLines: true,
    }),
  ];
}

// ---------------------------------------------------------------- render
const children = [];
const lines = source.split("\n");
// Where the reference list goes: right after the `## References` heading.  The
// list itself is built once the whole source has been read (see below).
let referencesAt = -1;
// Marks where the page turns to landscape for one table, and back again.
const TURN = Symbol("turn the page");

for (let i = 0; i < lines.length; i += 1) {
  const line = lines[i];
  const trimmed = line.trim();
  if (!trimmed) continue;

  const figureMatch = trimmed.match(/^!\[([^\]]+)\]\(([^)]+)\)$/);
  if (figureMatch) {
    const [label, caption] = figureMatch[1].split("|").map((s) => s.trim());
    children.push(...figure(figureMatch[2], label, caption));
    continue;
  }

    const tableMatch = trimmed.match(/^\[TABLE:([^\]|]+?)\s*\|\s*([^\]]+)\]$/);
    if (tableMatch) {
      const name = tableMatch[1].trim();
      const caption = tableMatch[2].trim();
      const digits = name.match(/(\d+)$/);
      const label = /tables/i.test(name)
        ? `Table S${digits ? digits[1] : ""}`
        : `Table ${digits ? digits[1] : ""}`;
      // The caption goes through inline() like a figure caption does, so the
      // italic markers the prose uses (*R*², *p*) are applied rather than
      // printed.  Passing the raw string left literal asterisks in the rendered
      // table captions while figure captions rendered correctly.  The size is
      // passed to inline() rather than set on the returned runs, because a
      // TextRun mutated after construction does not survive Word's export.
      const built = table(name);
      // a table too wide for the page takes its caption onto a landscape page
      if (built.landscape) children.push(TURN);
      children.push(para([text(`${label}. `, { bold: true, size: 18 }),
        ...inline(caption, 18)], { after: 100, keepNext: true, keepLines: true }));
      children.push(built.node);
      // Headings already provide their own top spacing.  In particular, do not
      // leave an empty paragraph after the final table before References.
      let next = i + 1;
      while (next < lines.length && !lines[next].trim()) next += 1;
      if (next >= lines.length || !lines[next].trim().startsWith("## References")) {
        children.push(para("", { after: 200 }));
      }
      if (built.landscape) children.push(TURN);
      continue;
    }

  if (trimmed.startsWith("### ")) { children.push(heading(resolveCitations(trimmed.slice(4)), 3)); continue; }
  if (trimmed.startsWith("## ")) {
    const title = trimmed.slice(3);
    // The supplement begins on a new page: it would otherwise start directly
    // under the last reference entry.  References do not: in the usual
    // biomedical order they follow the funding statement and run on from it.
    const startsPage = title === "Supplementary Material";
    children.push(heading(resolveCitations(title), 2,
                           { pageBreakBefore: startsPage }));
    if (title === "References") referencesAt = children.length;
    continue;
  }
  if (trimmed.startsWith("# ")) { children.push(heading(resolveCitations(trimmed.slice(2)), 1)); continue; }
  if (trimmed.startsWith("- ")) {
    children.push(para(inline(resolveCitations(trimmed.slice(2))), { indent: { left: 400 } }));
    continue;
  }
  // A line written as $$...$$ is a display equation: centred, on its own line,
  // with the same *italic* markup for symbols as the prose.
  if (trimmed.length > 4 && trimmed.startsWith("$$") && trimmed.endsWith("$$")) {
    children.push(para(inline(resolveCitations(trimmed.slice(2, -2).trim())), {
      alignment: AlignmentType.CENTER, before: 80, after: 140, keepLines: true,
    }));
    continue;
  }
  children.push(para(inline(resolveCitations(trimmed))));
}

// ---------------------------------------------------------------- references
// Numbered to match the in-text citations.  The prose cites [1], [2, 3, 4] and
// so on, so an unnumbered list leaves the reader unable to resolve any of them;
// the number has to be on the entry.
//
// The list is written under the `## References` heading wherever the source
// puts it -- after the funding statement and before the supplement, the order
// biomedical journals ask for -- and not at the end of the document.  It is
// inserted once the whole source has been read, so every citation is numbered
// by first appearance wherever it occurs.  A source without that heading gets
// the list at the end, as before.
const referenceParagraphs = order.map((key, index) => {
  const entry = references.find((item) => item.key === key);
  const parts = [
    `${entry.authors} (${entry.year}). `,
    entry.title.endsWith(".") ? entry.title : `${entry.title}. `,
    entry.venue,
    entry.volume ? ` ${entry.volume}` : "",
    entry.pages ? `, ${entry.pages}` : "",
    entry.doi ? `. doi:${entry.doi}` : "",
  ];
  return para([text(`${index + 1}. `, { size: 19 }),
    text(parts.join(""), { size: 19 })], { after: 90 });
});
children.splice(referencesAt === -1 ? children.length : referencesAt, 0,
                ...referenceParagraphs);

// A landscape table sits in a section of its own, with its caption: each TURN
// ends the section before it and starts the next one the other way round.
// docx swaps width and height itself when the orientation is landscape, so the
// portrait size is passed either way.
const page = (landscape) => ({
  page: {
    size: { width: 11906, height: 16838, ...(landscape ? { orientation: PageOrientation.LANDSCAPE } : {}) },
    margin: { top: 1134, right: 1134, bottom: 1134, left: 1134 },
  },
});
const sections = [];
let from = 0;
let landscape = false;
for (let i = 0; i <= children.length; i += 1) {
  if (i < children.length && children[i] !== TURN) continue;
  if (i > from) sections.push({ properties: page(landscape), children: children.slice(from, i) });
  if (i < children.length) { landscape = !landscape; from = i + 1; }
}

const doc = new Document({
  creator: "Zheng Ye",
  title: "Ratio-defined antibody-escape measurements",
  styles: { default: { document: { run: { font: FONT, size: 22, color: INK } } } },
  sections,
});

const output = path.join(HERE, "manuscript.docx");
Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(output, buffer);
  console.log(`wrote ${output} (${(buffer.length / 1024).toFixed(0)} KB)`);
  console.log(`  ${order.length} of ${references.length} references cited`);
  const uncited = references.filter((entry) => !order.includes(entry.key))
    .map((entry) => entry.key);
  if (uncited.length) console.log(`  uncited: ${uncited.join(", ")}`);
});
