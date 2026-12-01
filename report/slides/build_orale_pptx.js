// Builds report/slides/orale.pptx: an editable PowerPoint version of report/slides/orale.html (same 18 slides and notes).
// Structured deck: theme fonts and colours, one layout per slide frame, text in placeholders, native tables.
// Run from a folder where pptxgenjs is installed:
//   NODE_PATH=<folder>/node_modules node report/slides/build_orale_pptx.js <notes.json>
// notes.json maps slide ids to speaker notes (extracted from orale.html).
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const ASSETS = path.join(HERE, "orale-assets");
const NOTES = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const APPLY_THEME = process.env.APPLY_THEME;  // path to the pptx skill's scripts/apply_theme.js

// === THEME: change fonts and colours here (or later in PowerPoint: Design > Variants) ===
const THEME = {
  name: "Orale carta e inchiostro",
  headFontFace: "Georgia",
  bodyFontFace: "Georgia",
  colors: {
    dk1: "1A1A1A", lt1: "FAF9F7", dk2: "5B5753", lt2: "F1EDE6",
    accent1: "C41E3A", accent2: "E3DDD3", accent3: "EFE9DF", accent4: "8A8580", accent5: "2C6AA8", accent6: "B85C1F",
    hlink: "C41E3A", folHlink: "5B5753",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Posa della testa e serie temporali";
const C = pres.SchemeColor;
const W = 13.333, L = 1.04, R = W - 1.04, CW = R - L;

// === LAYOUTS ===
const folio = { slideNumber: { x: R - 0.6, y: 6.95, w: 0.6, h: 0.3, fontFace: THEME.headFontFace, fontSize: 14, color: C.text2, align: "right" } };
pres.defineSlideMaster({
  title: "COVER", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 1.25, y: 0.95, w: 9, h: 0.45, fontSize: 14, italic: true, color: C.accent1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 1.25, y: 1.5, w: 10.8, h: 2.3, fontSize: 66, color: C.text1, valign: "top", align: "left", margin: 0, fontFace: THEME.headFontFace }, text: "" } },
    { rect: { x: 1.25, y: 4.05, w: 1.8, h: 0.03, fill: { color: C.accent1 }, line: { type: "none" } } },
    { placeholder: { options: { name: "sub", type: "body", x: 1.25, y: 4.3, w: 10, h: 0.7, fontSize: 28, italic: true, color: C.text2, margin: 0, fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "meta", type: "body", x: 1.25, y: 6.1, w: 9, h: 0.75, fontSize: 13, color: C.text2, margin: 0, valign: "top" }, text: "" } },
  ],
});
const contentObjects = (extra = []) => [
  ...extra,
  { placeholder: { options: { name: "title", type: "title", x: L, y: 0.35, w: CW, h: 1.3, fontSize: 36, color: C.text1, valign: "bottom", align: "left", margin: 0, fontFace: THEME.headFontFace }, text: "" } },
  { rect: { x: L, y: 1.78, w: 1.25, h: 0.025, fill: { color: C.accent1 }, line: { type: "none" } } },
];
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 }, objects: contentObjects(), ...folio });
pres.defineSlideMaster({ title: "CLOSING", background: { color: C.background2 }, objects: contentObjects(), ...folio });
pres.defineSlideMaster({
  title: "OPENER", background: { color: C.background1 }, ...folio,
  objects: contentObjects([
    { placeholder: { options: { name: "letter", type: "body", x: 8.2, y: -0.9, w: 4.6, h: 7.2, fontSize: 400, bold: true, color: C.accent3, align: "right", valign: "top", margin: 0, fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "kicker", type: "body", x: L, y: 0.45, w: 6, h: 0.4, fontSize: 14, italic: true, color: C.accent1, margin: 0 }, text: "" } },
  ]),
});

// === HELPERS ===
const BODY_Y = 2.05;
function slide(master, section, id) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (NOTES[id]) s.addNotes(NOTES[id]);
  return s;
}
function text(s, t, o) {
  if (o && o.bold) t = [{ text: t, options: { bold: true } }];
  s.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 17, valign: "top", lineSpacingMultiple: 1.1, ...o });
}
function figure(s, file, alt, x, y, w, ratio, name) {
  const h = w / ratio;
  s.addShape(pres.shapes.RECTANGLE, { x: x - 0.06, y: y - 0.06, w: w + 0.12, h: h + 0.12, fill: { color: "FFFFFF" }, line: { color: THEME.colors.accent2, width: 0.75 }, objectName: name + " frame" });
  s.addImage({ path: path.join(ASSETS, file), x, y, w, h, altText: alt, objectName: name });
  return h;
}
function pair(s, lab1, t1, lab2, t2, got1 = false, y = BODY_Y, h = 1.2) {
  const w = (CW - 0.55) / 2;
  [[lab1, t1, got1], [lab2, t2, true]].forEach(([lab, t, got], i) => {
    const x = L + i * (w + 0.55);
    text(s, lab, { x, y, w, h: 0.35, fontSize: 15, italic: true, color: got ? C.accent1 : C.text2, objectName: `label ${i + 1}` });
    text(s, t, { x, y: y + 0.38, w, h, fontSize: 16, objectName: `text ${i + 1}` });
  });
}
function table(s, head, rows, widths, fontSize = 15, y = BODY_Y) {
  const hdr = head.map((h) => ({ text: h, options: { italic: true, color: C.accent1, fontFace: THEME.headFontFace, fontSize: fontSize + 1, border: [{ type: "none" }, { type: "none" }, { pt: 1.5, color: THEME.colors.dk1 }, { type: "none" }] } }));
  const body = rows.map((r) => r.map((c, j) => ({ text: c, options: { bold: j === 0, color: j === 1 ? C.text2 : C.text1, border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: THEME.colors.accent2 }, { type: "none" }] } })));
  s.addTable([hdr, ...body], { x: L, y, w: CW, colW: widths.map((p) => (CW * p) / 100), fontSize, fontFace: THEME.bodyFontFace, color: C.text1, valign: "top", margin: [7, 12, 7, 0], rowH: 0.52, objectName: "table" });
}
const META = "[Nome Cognome]\nNumerical Methods for Scientific Computing · LM-18 · 2026/27";

// === 1. Cover ===
pres.addSection({ title: "Introduzione" });
let s = slide("COVER", "Introduzione", "cover");
s.addText("Progetto A e progetto B", { placeholder: "kicker" });
s.addText("Posa della testa e serie temporali", { placeholder: "title" });
s.addText("Un confronto di metodi numerici", { placeholder: "sub" });
s.addText(META, { placeholder: "meta" });

// === 2. The problem ===
s = slide("CONTENT", "Introduzione", "problema");
s.addText("Dal volto a un indice di distrazione", { placeholder: "title" });
text(s, "La proposta del corso: una camera guarda chi guida, si stima dove punta la testa e se ne ricava una misura di distrazione.", { x: L, y: BODY_Y, w: 10.2, h: 0.75, color: C.text2, objectName: "lead" });
figure(s, "pipeline.png", "Schema della pipeline: dal fotogramma ai landmark, alla posa (progetto A), all’indice (progetto B)", 2.2, 3.0, 8.9, 1900 / 810, "pipeline figure");

// === 3. Two projects ===
s = slide("CONTENT", "Introduzione", "dueprogetti");
s.addText("Due progetti, due parti del programma", { placeholder: "title" });
[["A. Un fotogramma: la posa", "Da 30 landmark 2D e un modello 3D del volto, trovare rotazione e traslazione: 6 incognite, minimi quadrati non lineari.",
  ["Partenza lineare (DLT)", "Passo interno: Cholesky, QR, SVD", "Solutori: Gauss-Newton, Levenberg-Marquardt, gradiente, CG, ADAM", "Perdite robuste", "Partenza a caldo", "Affidabilità della posa"]],
 ["B. Una serie: l’indice", "Angoli a passi irregolari, con frame mancanti e un filtro già applicato: da qui l’indice di distrazione D/T.",
  ["Sistema delle spline: Thomas, Jacobi, Gauss-Seidel, SOR", "Interpolazione delle lacune", "Il filtro come ODE", "Fit polinomiali locali", "Quadratura dell’indice", "Monte Carlo e quasi-Monte Carlo"]]].forEach(([h, t, items], i) => {
  const w = (CW - 0.7) / 2, x = L + i * (w + 0.7);
  text(s, h, { x, y: BODY_Y, w, h: 0.5, fontSize: 26, fontFace: THEME.headFontFace, objectName: `column ${i + 1} heading` });
  text(s, t, { x, y: BODY_Y + 0.6, w, h: 1.25, objectName: `column ${i + 1} text` });
  s.addText(items.map((it, k) => ({ text: it, options: { bullet: { indent: 14 }, breakLine: k < items.length - 1 } })),
    { isTextBox: true, x, y: BODY_Y + 1.95, w, h: 2.6, margin: 0, fontSize: 15, color: C.text2, valign: "top", paraSpaceAfter: 5, objectName: `column ${i + 1} list` });
});

// === 4. Data ===
s = slide("CONTENT", "Introduzione", "dati");
s.addText("Tre fonti di dati, tre tipi di verità", { placeholder: "title" });
table(s, ["Fonte", "Verità", "Cosa può dimostrare"],
  [["Dati sintetici", "esatta", "accuratezza, per il modello che li genera"],
   ["Sigillum: 97 sessioni, 3 persone", "solo etichette di scenario", "statistiche reali; distratto contro sicuro"],
   ["Nostre 6 riprese, 2 partecipanti", "nessuna posa vera", "accordo tra metodi, non accuratezza"]], [38, 23, 39], 16);
text(s, "Sui dati reali misuro accordo, non accuratezza.", { x: L, y: 4.9, w: CW, h: 0.5, bold: true, objectName: "takeaway" });

// === 5. Method ===
s = slide("CONTENT", "Introduzione", "metodo");
s.addText("Ogni confronto ha la stessa struttura", { placeholder: "title" });
[["Previsione", "dalla teoria, scritta nel diario prima dell’esperimento"], ["Esperimento", "stessi problemi, partenze e arresto per tutti i metodi"],
 ["Risultati", "una figura e una tabella; mediane e quantili su molte prove"], ["Verdetto", "quale metodo, quando e perché; spiegare lo scarto dalla previsione"]].forEach(([h, t], i) => {
  const w = (CW - 3 * 0.35) / 4, x = L + i * (w + 0.35);
  s.addShape(pres.shapes.LINE, { x, y: BODY_Y + 0.15, w, h: 0, line: { color: THEME.colors.dk1, width: 1.25 }, objectName: `step ${i + 1} rule` });
  text(s, String(i + 1), { x, y: BODY_Y + 0.3, w, h: 0.4, fontSize: 22, italic: true, color: C.accent1, fontFace: THEME.headFontFace, objectName: `step ${i + 1} number` });
  text(s, h, { x, y: BODY_Y + 0.75, w, h: 0.5, fontSize: 26, fontFace: THEME.headFontFace, objectName: `step ${i + 1} heading` });
  text(s, t, { x, y: BODY_Y + 1.3, w, h: 1.1, fontSize: 15, color: C.text2, objectName: `step ${i + 1} text` });
});
text(s, "324 test, compresi errori inseriti apposta per vedere se i test li trovano.\nOgni affermazione dei verdetti è controllata dal codice sui numeri.\nSei revisioni indipendenti: ognuna ha trovato errori veri, corretti e riportati.",
  { x: L, y: 4.85, w: CW, h: 1.5, color: C.text2, lineSpacingMultiple: 1.3, objectName: "checks" });

// === 6. Project A opener ===
pres.addSection({ title: "Progetto A" });
s = slide("OPENER", "Progetto A", "a-problema");
s.addText("A", { placeholder: "letter" });
s.addText("Progetto A", { placeholder: "kicker" });
s.addText("La posa da 30 punti", { placeholder: "title" });
text(s, "min ½ ‖r(θ)‖²,   r = punti osservati − punti proiettati,   θ = (ω, t) ∈ ℝ⁶", { x: L, y: BODY_Y, w: CW, h: 0.6, fontSize: 25, fontFace: THEME.headFontFace, objectName: "formula" });
[["Unità diverse", "Le colonne del Jacobiano mescolano radianti e centimetri. Il numero di condizionamento va calcolato dopo averle scalate, altrimenti misura le unità e non la geometria."],
 ["Due difficoltà distinte", "Una posa può essere difficile per la geometria (pochi punti, quasi allineati) o per il residuo (rumore, outlier, volto sbagliato). Non sono la stessa cosa."]].forEach(([h, t], i) => {
  const w = (CW - 0.7) / 2, x = L + i * (w + 0.7);
  text(s, h, { x, y: 3.1, w, h: 0.5, fontSize: 26, fontFace: THEME.headFontFace, objectName: `column ${i + 1} heading` });
  text(s, t, { x, y: 3.7, w, h: 1.9, objectName: `column ${i + 1} text` });
});

// === 7. A in seven questions ===
s = slide("CONTENT", "Progetto A", "a-passi");
s.addText("Il progetto A in sette domande", { placeholder: "title" });
table(s, ["Passo", "Domanda", "Risposta, sui dati sintetici"],
  [["A1 Jacobiano", "È giusto?", "Sì: pendenze 1 e 2 contro le differenze finite"],
   ["A2 Partenza lineare", "La normalizzazione aiuta?", "Sul condizionamento sì (da 10⁴ a 7), sul rumore poco"],
   ["A3 Passo interno", "Cholesky basta?", "Sì alle pose realistiche; QR vicino a una degenerazione"],
   ["A4 Solutori", "Quale metodo?", "Levenberg-Marquardt (slide seguente)"],
   ["A5 Outlier", "Quale perdita?", "Tukey da una buona partenza, altrimenti Huber"],
   ["A6 Partenza", "Il frame precedente?", "Sì; il vantaggio di tempo dipende dalla nostra SVD lenta"],
   ["A7 Affidabilità", "Quale punteggio?", "La covarianza ordina bene; nessuna soglia fissa regge"]], [24, 28, 48]);

// === 8. A4 ===
s = slide("CONTENT", "Progetto A", "a4");
s.addText("A4. Levenberg-Marquardt arriva molto più lontano del previsto", { placeholder: "title" });
pair(s, "Previsto", "Nessun metodo affidabile oltre 90°. Gauss-Newton e LM con convergenza quadratica.",
  "Successo", "Da 150°: LM riesce nel 99% dei casi, CG nel 100%, Gauss-Newton nel 19%. LM ha ordine 1,14, non 2.");
figure(s, "basin.png", "Quota di prove che raggiungono il minimo in funzione dell’errore di partenza, per ciascun solutore", 3.35, 3.55, 6.6, 1600 / 672, "basin figure");

// === 9. A8 ===
s = slide("CONTENT", "Progetto A", "a8");
s.addText("A8. Sulle riprese, due motivazioni sintetiche non si vedono", { placeholder: "title" });
pair(s, "Covarianza", "Prevede 0,94° di variazione dello yaw a testa ferma; il jitter stimato è 0,11°.",
  "Perdite robuste", "Con mano o telefono sul volto, nessun fit robusto sposta la posa di oltre 5°.", true);
figure(s, "take.png", "Yaw di una ripresa: il nostro fit LM contro la matrice di MediaPipe; sotto, la loro differenza", 4.15, 3.5, 5.0, 1600 / 896, "take figure");

// === 10. Project B opener ===
pres.addSection({ title: "Progetto B" });
s = slide("OPENER", "Progetto B", "b-problema");
s.addText("B", { placeholder: "letter" });
s.addText("Progetto B", { placeholder: "kicker" });
s.addText("Dagli angoli all’indice", { placeholder: "title" });
text(s, "D/T = media nella finestra di g(θ),   g = gradino liscio a 20°", { x: L, y: BODY_Y, w: CW, h: 0.6, fontSize: 25, fontFace: THEME.headFontFace, objectName: "formula" });
[["Passi irregolari", "Mediana 64 ms, dal 5% al 95% tra 48 e 79 ms. Passi consecutivi correlati (0,45)."],
 ["Frame mancanti", "Senza testa il 42,5% dei frame nei distratti, il 15,7% nei sicuri. Le lacune dipendono dal comportamento."],
 ["Filtro già applicato", "Gli angoli salvati sono passati per una media mobile esponenziale con α = 0,5."]].forEach(([h, t], i) => {
  const w = (CW - 2 * 0.45) / 3, x = L + i * (w + 0.45);
  text(s, h, { x, y: 3.1, w, h: 0.5, fontSize: 24, fontFace: THEME.headFontFace, objectName: `column ${i + 1} heading` });
  text(s, t, { x, y: 3.7, w, h: 1.9, objectName: `column ${i + 1} text` });
});

// === 11. B in seven questions ===
s = slide("CONTENT", "Progetto B", "b-passi");
s.addText("Il progetto B in sette domande", { placeholder: "title" });
table(s, ["Passo", "Domanda", "Risposta"],
  [["B1 Dati reali", "Come sono le serie?", "Lacune brevi di numero, lunghe nel tempo"],
   ["B2 Sistema spline", "Quale solutore?", "Thomas; Gauss-Seidel e SOR più lenti del previsto"],
   ["B3 Lacune", "Quale interpolante?", "Con rumore il lineare (slide seguente)"],
   ["B4a EMA come ODE", "Cosa succede dopo un buco?", "Un errore amplificato, non un’esplosione"],
   ["B4b Fit locali", "Meglio dell’EMA?", "0,26° contro 0,98°, ma con 0,2 s di attesa"],
   ["B5 Quadratura", "Quale regola?", "Il trapezio: le lacune pesano molto di più"],
   ["B6 Incertezza", "Come stimarla?", "Variabili antitetiche o Sobol per la media"]], [24, 30, 46]);

// === 12. B3 ===
s = slide("CONTENT", "Progetto B", "b3");
s.addText("B3. Con il rumore, il lineare batte le spline", { placeholder: "title" });
pair(s, "Previsto", "Spline e cubica vicine fino a 0,5 s; il grado alto peggiora con il rumore.",
  "Successo", "Rumore 0,4°, lacuna 0,4 s: lineare 0,43°, spline 0,80°. Nei casi peggiori vince la cubica.");
figure(s, "gaps.png", "Errore mediano nella lacuna in funzione della durata, senza rumore e con rumore di 0,4 gradi", 3.35, 3.55, 6.6, 1600 / 672, "gaps figure");

// === 13. B5 ===
s = slide("CONTENT", "Progetto B", "b5");
s.addText("B5. Simpson adattivo ha saltato un picco intero", { placeholder: "title" });
pair(s, "L’errore", "I primi cinque punti cadono su tratti piatti: il test locale passa e il picco non viene mai visto. D/T 0,24% invece di 19,1%.",
  "La lezione", "Una stima locale non è una garanzia globale. Corretto ripartendo da ogni nodo della spline.", true);
figure(s, "quadrature.png", "Sinistra: errore di trapezio e Simpson contro il numero di intervalli. Destra: Romberg e Simpson adattivo sulla spline", 3.75, 3.75, 5.8, 1600 / 672, "quadrature figure");
text(s, "Le regole concordano entro 0,02 punti; le lacune spostano l’indice di 7.", { x: L, y: 6.35, w: CW, h: 0.45, bold: true, objectName: "takeaway" });

// === 14. Real data ===
s = slide("CONTENT", "Progetto B", "reali");
s.addText("Sui dati reali conta che cosa si misura, non il metodo", { placeholder: "title" });
text(s, "B7, sessioni Sigillum", { x: L, y: BODY_Y, w: 3.9, h: 0.35, fontSize: 15, italic: true, color: C.text2, objectName: "label 1" });
text(s, "Solo yaw: AUC 0,53–0,55. Con i frame mancanti contati come distrazione: 0,61. La quota di frame mancanti da sola: 0,665. Cambiare regola di quadratura: AUC ±0,0004.", { x: L, y: BODY_Y + 0.38, w: 3.9, h: 1.9, fontSize: 16, objectName: "text 1" });
text(s, "B8, nostre riprese", { x: L, y: BODY_Y + 2.45, w: 3.9, h: 0.35, fontSize: 15, italic: true, color: C.accent1, objectName: "label 2" });
text(s, "Yaw 0,81; yaw e pitch 0,88; testa e occhi 0,996 per istruzione, 0,955 per frame.", { x: L, y: BODY_Y + 2.83, w: 3.9, h: 1.0, fontSize: 16, objectName: "text 2" });
figure(s, "scores.png", "AUC di ogni punteggio su tutte le istruzioni, per frame e per singola ripresa", 5.45, BODY_Y + 0.1, 6.8, 1440 / 608, "scores figure");
text(s, "Due persone e cue istruiti: una dimostrazione, non una validazione.", { x: L, y: 6.3, w: CW, h: 0.45, bold: true, objectName: "takeaway" });

// === 15. Lessons ===
pres.addSection({ title: "Conclusioni" });
s = slide("CONTENT", "Conclusioni", "lezioni");
s.addText("Tre lezioni", { placeholder: "title" });
[["I vincitori attesi hanno perso, in modo istruttivo", "LM e CG arrivano molto oltre il bacino previsto; il lineare batte le spline con il rumore; dopo un buco gli integratori espliciti non esplodono."],
 ["Un confronto vale quanto il modello su cui è fatto", "Le motivazioni di perdite robuste e covarianza non si vedono sulle riprese; in B5 la classifica delle regole per le lacune dipende dalla legge assunta."],
 ["Gli errori numerici sono piccoli rispetto a quelli dei dati", "Nelle prove separate le regole di quadratura concordano entro centesimi di punto; lacune e grandezze misurate spostano l’indice di punti interi."]].forEach(([h, t], i) => {
  const y = BODY_Y + i * 1.5;
  text(s, String(i + 1), { x: L, y: y - 0.1, w: 0.6, h: 0.9, fontSize: 60, color: C.accent1, fontFace: THEME.headFontFace, objectName: `lesson ${i + 1} number` });
  text(s, h, { x: L + 0.85, y, w: CW - 0.85, h: 0.5, fontSize: 25, fontFace: THEME.headFontFace, objectName: `lesson ${i + 1} heading` });
  text(s, t, { x: L + 0.85, y: y + 0.55, w: CW - 0.85, h: 0.8, fontSize: 15, color: C.text2, objectName: `lesson ${i + 1} text` });
});

// === 16. Limits ===
s = slide("CONTENT", "Conclusioni", "limiti");
s.addText("Limiti", { placeholder: "title" });
const lim = ["Nessuna posa vera sui dati reali: lì misuro accordo, non accuratezza.", "Poche persone: 3 nelle sessioni Sigillum, 2 nelle riprese.",
  "Per i primi passi di A la precedenza delle previsioni risulta solo dal diario.", "I modelli sintetici di rumore e lacune li abbiamo scelti noi.",
  "La propagazione completa, dai landmark all’indice, non è stata misurata.", "I tempi sono di codice Python: il confronto onesto è sul numero di valutazioni."];
s.addText(lim.map((t, k) => ({ text: t, options: { bullet: { indent: 18 }, breakLine: k < lim.length - 1 } })),
  { isTextBox: true, x: L, y: BODY_Y, w: CW, h: 4.4, margin: 0, fontSize: 21, color: C.text1, valign: "top", paraSpaceAfter: 12, objectName: "limits list" });

// === 17. Conclusions ===
s = slide("CLOSING", "Conclusioni", "conclusioni");
s.addText("Le scelte, alla fine", { placeholder: "title" });
[["Progetto A", "Levenberg-Marquardt partendo dal frame precedente, o dalla DLT normalizzata. Cholesky per il passo interno alle pose realistiche. Tukey da una buona partenza quando ci sono outlier, altrimenti Huber."],
 ["Progetto B", "Thomas per le spline. Interpolazione lineare per le lacune brevi. Il filtro con la formula esatta della sua ODE. Il trapezio per l’indice. Antitetiche o Sobol per la sua media."]].forEach(([h, t], i) => {
  const w = (CW - 0.7) / 2, x = L + i * (w + 0.7);
  text(s, h, { x, y: BODY_Y, w, h: 0.5, fontSize: 26, fontFace: THEME.headFontFace, objectName: `column ${i + 1} heading` });
  text(s, t, { x, y: BODY_Y + 0.6, w, h: 2.2, objectName: `column ${i + 1} text` });
});
text(s, "Ogni scelta vale nelle condizioni provate; sui dati reali decide che cosa si misura.", { x: L, y: 5.3, w: CW, h: 0.5, bold: true, objectName: "takeaway" });

// === 18. Thanks ===
s = slide("COVER", "Conclusioni", "grazie");
s.addText("Grazie per l’attenzione", { placeholder: "title" });
s.addText("Domande?", { placeholder: "sub" });
s.addText(META, { placeholder: "meta" });

(async () => {
  const out = path.join(HERE, "orale.pptx");
  await pres.writeFile({ fileName: out });
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(out, THEME);
  console.log("written", out);
})();
