"""Builds report/slides/orale.html: the oral-exam deck (Italian), Paper & Ink style, fixed 1920x1080 stage.

Slide text is written here; speaker notes are taken from the <aside> of each slide in report/slides/project/slides/,
the source of the first version of the deck, so both versions say the same thing.
Run: .venv/bin/python report/slides/build_orale.py
"""
import html
import re
from pathlib import Path

HERE = Path(__file__).parent
BASE = Path.home() / ".claude/plugins/cache/frontend-slides/frontend-slides/2.1.0/skills/frontend-slides/viewport-base.css"
OLD = HERE / "project/slides"


EXTRA_NOTES = {"grazie": "Ringraziare e restare a disposizione per le domande. Se c’è un momento di silenzio, proporre tu un punto da approfondire: per esempio perché LM ha ordine 1,14 (A4) o l’episodio di Simpson adattivo (B5)."}


def notes(slide_id):
    if slide_id in EXTRA_NOTES:
        return html.escape(EXTRA_NOTES[slide_id])
    m = re.search(r"<aside>(.*?)</aside>", (OLD / f"{slide_id}.html").read_text(), re.S)
    return html.escape(m.group(1).strip()) if m else ""


def img(name, alt, w, h):
    return f'<img class="figure" src="orale-assets/{name}" alt="{alt}" style="width:{w}px;height:{h}px">'


def pair(lab1, t1, lab2, t2, got1=False):
    c1 = "lab got" if got1 else "lab"
    return (f'<div class="pair r d2"><div><p class="{c1}">{lab1}</p><p class="t">{t1}</p></div>'
            f'<div><p class="lab got">{lab2}</p><p class="t">{t2}</p></div></div>')


def table(head, rows, widths, size=30):
    ths = "".join(f'<th style="width:{w}%">{h}</th>' for h, w in zip(head, widths))
    trs = "".join(f'<tr class="row" style="--i:{i}">' + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for i, r in enumerate(rows))
    return f'<table class="tbl" style="font-size:{size}px"><tr>{ths}</tr>{trs}</table>'


def content(title, body, n, kicker=""):
    k = f'<p class="kicker r d1">{kicker}</p>' if kicker else ""
    return f'<div class="content">{k}<h2 class="r d1">{title}</h2><div class="hr r d1"></div>{body}</div><p class="folio">{n}</p>'


S = []  # (slide id, extra classes, inner html)

# === 1. Cover ===
S.append(("cover", "cover", """
<div class="wrap"><p class="kicker r d1">Progetto A e progetto B</p>
<h1 class="r d2">Posa della testa e serie temporali</h1><div class="rule"></div>
<p class="sub r d3">Un confronto di metodi numerici</p></div>
<p class="meta r d4">[Nome Cognome]<br>Numerical Methods for Scientific Computing · LM-18 · 2026/27</p>"""))

# === 2. The problem ===
S.append(("problema", "", content("Dal volto a un indice di distrazione",
    '<p class="lead r d2">La proposta del corso: una camera guarda chi guida, si stima dove punta la testa e se ne ricava una misura di distrazione.</p>'
    f'<div class="fig r d3">{img("pipeline.png", "Schema della pipeline: dal fotogramma ai landmark, alla posa (progetto A), all’indice (progetto B)", 1300, 554)}</div>', 2)))

# === 3. Two projects ===
S.append(("dueprogetti", "", content("Due progetti, due parti del programma", """
<div class="cols r d2">
<div><p class="colh">A. Un fotogramma: la posa</p><p class="t">Da 30 landmark 2D e un modello 3D del volto, trovare rotazione e traslazione: 6 incognite, minimi quadrati non lineari.</p>
<p class="list">Partenza lineare (DLT) · Passo interno: Cholesky, QR, SVD · Solutori: Gauss-Newton, Levenberg-Marquardt, gradiente, CG, ADAM · Perdite robuste · Partenza a caldo · Affidabilità della posa</p></div>
<div><p class="colh">B. Una serie: l’indice</p><p class="t">Angoli a passi irregolari, con frame mancanti e un filtro già applicato: da qui l’indice di distrazione D/T.</p>
<p class="list">Sistema delle spline: Thomas, Jacobi, Gauss-Seidel, SOR · Interpolazione delle lacune · Il filtro come ODE · Fit polinomiali locali · Quadratura dell’indice · Monte Carlo e quasi-Monte Carlo</p></div>
</div>""", 3)))

# === 4. Data ===
S.append(("dati", "", content("Tre fonti di dati, tre tipi di verità",
    table(["Fonte", "Verità", "Cosa può dimostrare"],
          [["Dati sintetici", "esatta", "accuratezza, per il modello che li genera"],
           ["Sigillum: 97 sessioni, 3 persone", "solo etichette di scenario", "statistiche reali; distratto contro sicuro"],
           ["Nostre 6 riprese, 2 partecipanti", "nessuna posa vera", "accordo tra metodi, non accuratezza"]],
          [34, 26, 40], 38)
    + '<p class="take r d4">Sui dati reali misuro accordo, non accuratezza.</p>', 4)))

# === 5. Method ===
S.append(("metodo", "", content("Ogni confronto ha la stessa struttura", """
<div class="steps r d2">
<div><p class="num">1</p><p class="colh">Previsione</p><p class="t2">dalla teoria, scritta nel diario prima dell’esperimento</p></div>
<div><p class="num">2</p><p class="colh">Esperimento</p><p class="t2">stessi problemi, partenze e arresto per tutti i metodi</p></div>
<div><p class="num">3</p><p class="colh">Risultati</p><p class="t2">una figura e una tabella; mediane e quantili su molte prove</p></div>
<div><p class="num">4</p><p class="colh">Verdetto</p><p class="t2">quale metodo, quando e perché; spiegare lo scarto dalla previsione</p></div>
</div>
<p class="checks r d3">324 test, compresi errori inseriti apposta per vedere se i test li trovano.<br>
Ogni affermazione dei verdetti è controllata dal codice sui numeri.<br>
Sei revisioni indipendenti: ognuna ha trovato errori veri, corretti e riportati.</p>""", 5)))

# === 6. Project A opener ===
S.append(("a-problema", "opener", """
<p class="bigletter r d1">A</p>
<div class="content"><p class="kicker r d1">Progetto A</p><h2 class="r d1">La posa da 30 punti</h2><div class="hr r d1"></div>
<p class="formula r d2">min ½ ‖r(θ)‖²,&nbsp;&nbsp; r = punti osservati − punti proiettati,&nbsp;&nbsp; θ = (ω, t) ∈ ℝ⁶</p>
<div class="cols r d3">
<div><p class="colh">Unità diverse</p><p class="t">Le colonne del Jacobiano mescolano radianti e centimetri. Il numero di condizionamento va calcolato dopo averle scalate, altrimenti misura le unità e non la geometria.</p></div>
<div><p class="colh">Due difficoltà distinte</p><p class="t">Una posa può essere difficile per la geometria (pochi punti, quasi allineati) o per il residuo (rumore, outlier, volto sbagliato). Non sono la stessa cosa.</p></div>
</div></div><p class="folio">6</p>"""))

# === 7. A in seven questions ===
S.append(("a-passi", "", content("Il progetto A in sette domande",
    table(["Passo", "Domanda", "Risposta, sui dati sintetici"],
          [["A1 Jacobiano", "È giusto?", "Sì: pendenze 1 e 2 contro le differenze finite"],
           ["A2 Partenza lineare", "La normalizzazione aiuta?", "Sul condizionamento sì (da 10⁴ a 7), sul rumore poco"],
           ["A3 Passo interno", "Cholesky basta?", "Sì alle pose realistiche; QR vicino a una degenerazione"],
           ["A4 Solutori", "Quale metodo?", "Levenberg-Marquardt (slide seguente)"],
           ["A5 Outlier", "Quale perdita?", "Tukey da una buona partenza, altrimenti Huber"],
           ["A6 Partenza", "Il frame precedente?", "Sì; il vantaggio di tempo dipende dalla nostra SVD lenta"],
           ["A7 Affidabilità", "Quale punteggio?", "La covarianza ordina bene; nessuna soglia fissa regge"]],
          [24, 28, 48]), 7)))

# === 8. A4 ===
S.append(("a4", "", content("A4. Levenberg-Marquardt arriva molto più lontano del previsto",
    pair("Previsto", "Nessun metodo affidabile oltre 90°. Gauss-Newton e LM con convergenza quadratica.",
         "Successo", "Da 150°: LM riesce nel 99% dei casi, CG nel 100%, Gauss-Newton nel 19%. LM ha ordine 1,14, non 2.")
    + f'<div class="fig r d3">{img("basin.png", "Quota di prove che raggiungono il minimo in funzione dell’errore di partenza, per ciascun solutore", 1060, 445)}</div>', 8)))

# === 9. A8 ===
S.append(("a8", "", content("A8. Sulle riprese, due motivazioni sintetiche non si vedono",
    pair("Covarianza", "Prevede 0,94° di variazione dello yaw a testa ferma; il jitter stimato è 0,11°.",
         "Perdite robuste", "Con mano o telefono sul volto, nessun fit robusto sposta la posa di oltre 5°.", got1=True)
    + f'<div class="fig r d3">{img("take.png", "Yaw di una ripresa: il nostro fit LM contro la matrice di MediaPipe; sotto, la loro differenza", 800, 448)}</div>', 9)))

# === 10. Project B opener ===
S.append(("b-problema", "opener", """
<p class="bigletter r d1">B</p>
<div class="content"><p class="kicker r d1">Progetto B</p><h2 class="r d1">Dagli angoli all’indice</h2><div class="hr r d1"></div>
<p class="formula r d2">D/T = media nella finestra di g(θ),&nbsp;&nbsp; g = gradino liscio a 20°</p>
<div class="cols three r d3">
<div><p class="colh">Passi irregolari</p><p class="t">Mediana 64 ms, dal 5% al 95% tra 48 e 79 ms. Passi consecutivi correlati (0,45).</p></div>
<div><p class="colh">Frame mancanti</p><p class="t">Senza testa il 42,5% dei frame nei distratti, il 15,7% nei sicuri. Le lacune dipendono dal comportamento.</p></div>
<div><p class="colh">Filtro già applicato</p><p class="t">Gli angoli salvati sono passati per una media mobile esponenziale con α = 0,5.</p></div>
</div></div><p class="folio">10</p>"""))

# === 11. B in seven questions ===
S.append(("b-passi", "", content("Il progetto B in sette domande",
    table(["Passo", "Domanda", "Risposta"],
          [["B1 Dati reali", "Come sono le serie?", "Lacune brevi di numero, lunghe nel tempo"],
           ["B2 Sistema spline", "Quale solutore?", "Thomas; Gauss-Seidel e SOR più lenti del previsto"],
           ["B3 Lacune", "Quale interpolante?", "Con rumore il lineare (slide seguente)"],
           ["B4a EMA come ODE", "Cosa succede dopo un buco?", "Un errore amplificato, non un’esplosione"],
           ["B4b Fit locali", "Meglio dell’EMA?", "0,26° contro 0,98°, ma con 0,2 s di attesa"],
           ["B5 Quadratura", "Quale regola?", "Il trapezio: le lacune pesano molto di più"],
           ["B6 Incertezza", "Come stimarla?", "Variabili antitetiche o Sobol per la media"]],
          [24, 30, 46]), 11)))

# === 12. B3 ===
S.append(("b3", "", content("B3. Con il rumore, il lineare batte le spline",
    pair("Previsto", "Spline e cubica vicine fino a 0,5 s; il grado alto peggiora con il rumore.",
         "Successo", "Rumore 0,4°, lacuna 0,4 s: lineare 0,43°, spline 0,80°. Nei casi peggiori vince la cubica.")
    + f'<div class="fig r d3">{img("gaps.png", "Errore mediano nella lacuna in funzione della durata, senza rumore e con rumore di 0,4 gradi", 1060, 445)}</div>', 12)))

# === 13. B5 ===
S.append(("b5", "", content("B5. Simpson adattivo ha saltato un picco intero",
    pair("L’errore", "I primi cinque punti cadono su tratti piatti: il test locale passa e il picco non viene mai visto. D/T 0,24% invece di 19,1%.",
         "La lezione", "Una stima locale non è una garanzia globale. Corretto ripartendo da ogni nodo della spline.", got1=True)
    + f'<div class="fig r d3">{img("quadrature.png", "Sinistra: errore di trapezio e Simpson contro il numero di intervalli. Destra: Romberg e Simpson adattivo sulla spline", 880, 370)}</div>'
    + '<p class="take r d4">Le regole concordano entro 0,02 punti; le lacune spostano l’indice di 7.</p>', 13)))

# === 14. Real data ===
S.append(("reali", "", content("Sui dati reali conta che cosa si misura, non il metodo", """
<div class="split r d2">
<div class="stack">
<div><p class="lab">B7, sessioni Sigillum</p><p class="t">Solo yaw: AUC 0,53–0,55. Con i frame mancanti contati come distrazione: 0,61. La quota di frame mancanti da sola: 0,665. Cambiare regola di quadratura: AUC ±0,0004.</p></div>
<div><p class="lab got">B8, nostre riprese</p><p class="t">Yaw 0,81; yaw e pitch 0,88; testa e occhi 0,996 per istruzione, 0,955 per frame.</p></div>
</div>""" + f'<div class="fig">{img("scores.png", "AUC di ogni punteggio su tutte le istruzioni, per frame e per singola ripresa", 1060, 448)}</div></div>'
    + '<p class="take r d4">Due persone e cue istruiti: una dimostrazione, non una validazione.</p>', 14)))

# === 15. Lessons ===
S.append(("lezioni", "", content("Tre lezioni", """
<div class="lessons">
<div class="lesson r d2"><p class="big">1</p><div><p class="colh">I vincitori attesi hanno perso, in modo istruttivo</p><p class="t2">LM e CG arrivano molto oltre il bacino previsto; il lineare batte le spline con il rumore; dopo un buco gli integratori espliciti non esplodono.</p></div></div>
<div class="lesson r d3"><p class="big">2</p><div><p class="colh">Un confronto vale quanto il modello su cui è fatto</p><p class="t2">Le motivazioni di perdite robuste e covarianza non si vedono sulle riprese; in B5 la classifica delle regole per le lacune dipende dalla legge assunta.</p></div></div>
<div class="lesson r d4"><p class="big">3</p><div><p class="colh">Gli errori numerici sono piccoli rispetto a quelli dei dati</p><p class="t2">Nelle prove separate le regole di quadratura concordano entro centesimi di punto; lacune e grandezze misurate spostano l’indice di punti interi.</p></div></div>
</div>""", 15)))

# === 16. Limits ===
S.append(("limiti", "", content("Limiti", """
<ul class="limits">
<li class="r d2">Nessuna posa vera sui dati reali: lì misuro accordo, non accuratezza.</li>
<li class="r d2">Poche persone: 3 nelle sessioni Sigillum, 2 nelle riprese.</li>
<li class="r d3">Per i primi passi di A la precedenza delle previsioni risulta solo dal diario.</li>
<li class="r d3">I modelli sintetici di rumore e lacune li abbiamo scelti noi.</li>
<li class="r d4">La propagazione completa, dai landmark all’indice, non è stata misurata.</li>
<li class="r d4">I tempi sono di codice Python: il confronto onesto è sul numero di valutazioni.</li>
</ul>""", 16)))

# === 17. Conclusions ===
S.append(("conclusioni", "closing", content("Le scelte, alla fine", """
<div class="cols r d2">
<div><p class="colh">Progetto A</p><p class="t">Levenberg-Marquardt partendo dal frame precedente, o dalla DLT normalizzata. Cholesky per il passo interno alle pose realistiche. Tukey da una buona partenza quando ci sono outlier, altrimenti Huber.</p></div>
<div><p class="colh">Progetto B</p><p class="t">Thomas per le spline. Interpolazione lineare per le lacune brevi. Il filtro con la formula esatta della sua ODE. Il trapezio per l’indice. Antitetiche o Sobol per la sua media.</p></div>
</div>
<p class="take r d4">Ogni scelta vale nelle condizioni provate; sui dati reali decide che cosa si misura.</p>""", 17)))

# === 18. Thanks ===
S.append(("grazie", "cover", """
<div class="wrap" style="top:330px"><h1 class="r d2">Grazie per l’attenzione</h1><div class="rule"></div>
<p class="sub r d3">Domande?</p></div>
<p class="meta r d4">[Nome Cognome]<br>Numerical Methods for Scientific Computing · LM-18 · 2026/27</p>"""))

CSS = """
/* === THEME (Paper & Ink): change colours and fonts here === */
:root{--stage-bg:#1a1a1a;--slide-bg:#faf9f7;--ink:#1a1a1a;--soft:#5b5753;--red:#c41e3a;--line:#e3ddd3;--panel:#f1ede6;
--display:'Cormorant Garamond',Georgia,serif;--body:'Source Serif 4',Georgia,serif;--ease:cubic-bezier(.16,1,.3,1)}
.slide{font-family:var(--body);color:var(--ink)}

/* === ENTRANCE ANIMATIONS: .r elements fade up when the slide becomes visible === */
.r{opacity:0;transform:translateY(22px);transition:opacity .8s var(--ease),transform .8s var(--ease)}
.visible .r{opacity:1;transform:none}.d1{transition-delay:.08s}.d2{transition-delay:.22s}.d3{transition-delay:.4s}.d4{transition-delay:.6s}
.row{opacity:0;transition:opacity .5s var(--ease);transition-delay:calc(.25s + var(--i)*.07s)}.visible .row{opacity:1}

/* === COVER === */
.cover .wrap{position:absolute;left:180px;top:170px;width:1400px}
.cover h1{font-family:var(--display);font-weight:600;font-size:150px;line-height:.98}
.rule{width:0;height:3px;background:var(--red);margin:60px 0 44px;transition:width 1.1s var(--ease) .5s}.visible .rule{width:260px}
.sub{font-family:var(--display);font-style:italic;font-size:56px;color:var(--soft)}
.meta{position:absolute;left:180px;bottom:120px;font-size:26px;color:var(--soft);line-height:1.6}
.kicker{font-size:28px;color:var(--red);font-style:italic;margin-bottom:28px}
.cover .kicker{margin-bottom:48px}

/* === CONTENT SLIDES: title, red rule, body in a column === */
.content{position:absolute;left:150px;right:150px;top:100px;bottom:120px;display:flex;flex-direction:column}
h2{font-family:var(--display);font-weight:600;font-size:76px;line-height:1.02;margin-bottom:22px}
.hr{height:2px;background:var(--red);width:180px;margin-bottom:44px;flex:none}
.folio{position:absolute;right:150px;bottom:64px;font-family:var(--display);font-size:30px;color:var(--soft)}
.lead{font-size:34px;line-height:1.4;color:var(--soft);max-width:1450px}
.take{font-size:34px;font-weight:600;margin-top:40px}
.t{font-size:34px;line-height:1.45}.t2{font-size:31px;line-height:1.45;color:var(--soft)}
.colh{font-family:var(--display);font-weight:600;font-size:54px;line-height:1.1;margin-bottom:16px}
.list{font-size:29px;line-height:1.6;color:var(--soft);margin-top:28px}
.lab{font-style:italic;color:var(--soft);font-size:30px;margin-bottom:10px}.lab.got{color:var(--red)}

/* === FIGURES (matplotlib plots on white, framed lightly) === */
.fig{flex:1;display:flex;justify-content:center;align-items:flex-start;min-height:0}
.figure{object-fit:contain;background:#fff;padding:10px;box-shadow:0 0 0 1px var(--line)}

/* === TWO / THREE COLUMNS, PREDICTION PAIR, STEPS === */
.cols{display:grid;grid-template-columns:1fr 1fr;gap:96px;margin-top:12px}.cols.three{grid-template-columns:1fr 1fr 1fr;gap:64px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:80px;margin-bottom:36px}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:48px;margin-bottom:96px;margin-top:24px}
.steps>div{border-top:2px solid var(--ink);padding-top:24px}
.num{font-family:var(--display);font-style:italic;font-size:44px;color:var(--red);margin-bottom:6px}
.checks{font-size:34px;line-height:1.7;color:var(--soft)}
.split{display:grid;grid-template-columns:560px 1fr;gap:56px;align-items:start}
.stack{display:flex;flex-direction:column;gap:40px}

/* === TABLES === */
.tbl{border-collapse:collapse;width:100%}
.tbl th{font-family:var(--display);font-style:italic;font-weight:500;color:var(--red);font-size:32px;text-align:left;padding:0 24px 16px 0;border-bottom:2px solid var(--ink)}
.tbl td{padding:19px 24px 19px 0;border-bottom:1px solid var(--line);line-height:1.3;vertical-align:top}
.tbl td:first-child{font-weight:600}.tbl td:nth-child(2){color:var(--soft)}

/* === SECTION OPENERS: a large pale letter behind the content === */
.bigletter{position:absolute;right:110px;top:-60px;font-family:var(--display);font-weight:600;font-size:820px;line-height:1;color:#efe9df}
.formula{font-family:var(--display);font-size:50px;margin-bottom:64px}

/* === LESSONS, LIMITS, CLOSING === */
.lessons{display:flex;flex-direction:column;gap:60px}
.lesson{display:flex;gap:48px;align-items:flex-start}
.big{font-family:var(--display);font-size:130px;line-height:.85;color:var(--red);width:70px;flex:none}
.limits{font-size:42px;line-height:1.45;padding-left:48px}.limits li{margin-bottom:26px}.limits li::marker{color:var(--red)}
.closing{--slide-bg:#f4efe6}

/* === PRESENTER NOTES PANEL (outside the stage, toggled with N) === */
.notes{display:none}
#notesPanel{position:fixed;left:0;right:0;bottom:0;max-height:38vh;overflow:auto;background:rgba(20,20,20,.94);color:#eee;
font:17px/1.5 'Source Serif 4',Georgia,serif;padding:18px 28px 22px;z-index:2000;display:none}
#notesPanel.show{display:block}#notesPanel b{color:#f08a9c;font-weight:600}
#counter{position:fixed;right:16px;bottom:12px;color:#888;font:13px sans-serif;z-index:1500}

/* === INLINE EDITING (press E, or hover the top-left corner) === */
.edit-hotzone{position:fixed;top:0;left:0;width:80px;height:80px;z-index:10000;cursor:pointer}
.edit-toggle{position:fixed;top:14px;left:14px;opacity:0;pointer-events:none;transition:opacity .3s;z-index:10001;border:0;border-radius:8px;padding:8px 12px;background:#c41e3a;color:#fff;font:14px sans-serif}
.edit-toggle.show,.edit-toggle.active{opacity:1;pointer-events:auto}
body.editing [contenteditable]{outline:2px dashed rgba(196,30,58,.5);outline-offset:4px}
"""

JS = """
/* === SLIDE PRESENTATION CONTROLLER === */
class SlidePresentation{
  constructor(){this.slides=[...document.querySelectorAll('.slide')];this.cur=0;this.stage=document.getElementById('deckStage');
    this.panel=document.getElementById('notesPanel');this.counter=document.getElementById('counter');
    this.fit();addEventListener('resize',()=>this.fit());this.keys();this.touch();
    addEventListener('wheel',e=>{if(document.body.classList.contains('editing'))return;clearTimeout(this.wt);this.wt=setTimeout(()=>this.go(this.cur+(e.deltaY>0?1:-1)),60)},{passive:true});
    this.go((parseInt(location.hash.slice(1))||1)-1);}
  fit(){const f=Math.min(innerWidth/1920,innerHeight/1080);this.stage.style.transform=`translate(${(innerWidth-1920*f)/2}px,${(innerHeight-1080*f)/2}px) scale(${f})`;}
  go(i){this.cur=Math.max(0,Math.min(i,this.slides.length-1));
    this.slides.forEach((s,k)=>{s.classList.toggle('active',k===this.cur);s.classList.remove('visible')});
    requestAnimationFrame(()=>requestAnimationFrame(()=>this.slides[this.cur].classList.add('visible')));
    const n=this.slides[this.cur].querySelector('.notes');this.panel.innerHTML=`<b>Slide ${this.cur+1}</b> — `+(n?n.innerHTML:'');
    this.counter.textContent=`${this.cur+1} / ${this.slides.length}`;history.replaceState(null,'','#'+(this.cur+1));}
  keys(){addEventListener('keydown',e=>{if(e.target.isContentEditable)return;
    if(['ArrowRight','ArrowDown',' ','PageDown'].includes(e.key)){e.preventDefault();this.go(this.cur+1)}
    if(['ArrowLeft','ArrowUp','PageUp'].includes(e.key)){e.preventDefault();this.go(this.cur-1)}
    if(e.key==='Home')this.go(0);if(e.key==='End')this.go(this.slides.length-1);
    if(e.key==='n'||e.key==='N')this.panel.classList.toggle('show');
    if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}});}
  touch(){let x=0;addEventListener('touchstart',e=>x=e.touches[0].clientX,{passive:true});
    addEventListener('touchend',e=>{const d=e.changedTouches[0].clientX-x;if(Math.abs(d)>50)this.go(this.cur+(d<0?1:-1))},{passive:true});}
}
const deck=new SlidePresentation();

/* === INLINE EDITOR: E toggles editing; edits are kept in this browser; Ctrl+S saves a copy of the file === */
const editor={isActive:false,sel:'.slide h1,.slide h2,.slide p,.slide li,.slide td,.slide th',
  toggleEditMode(){this.isActive=!this.isActive;document.body.classList.toggle('editing',this.isActive);
    document.getElementById('editToggle').classList.toggle('active',this.isActive);
    document.querySelectorAll(this.sel).forEach(el=>{if(this.isActive)el.setAttribute('contenteditable','true');else el.removeAttribute('contenteditable')});
    if(!this.isActive)this.store();},
  store(){try{localStorage.setItem('orale-edits',JSON.stringify([...document.querySelectorAll(this.sel)].map(e=>e.innerHTML)))}catch(e){}},
  restore(){try{const v=JSON.parse(localStorage.getItem('orale-edits')||'null');if(!v)return;const els=[...document.querySelectorAll(this.sel)];if(v.length===els.length)els.forEach((e,i)=>e.innerHTML=v[i])}catch(e){}},
  save(){if(this.isActive)this.toggleEditMode();const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['<!DOCTYPE html>\\n'+document.documentElement.outerHTML],{type:'text/html'}));a.download='orale.html';a.click();}};
editor.restore();
const hz=document.querySelector('.edit-hotzone'),et=document.getElementById('editToggle');let ht=null;
et.addEventListener('click',()=>editor.toggleEditMode());hz.addEventListener('click',()=>editor.toggleEditMode());
hz.addEventListener('mouseenter',()=>{clearTimeout(ht);et.classList.add('show')});
hz.addEventListener('mouseleave',()=>{ht=setTimeout(()=>{if(!editor.isActive)et.classList.remove('show')},400)});
et.addEventListener('mouseenter',()=>clearTimeout(ht));
et.addEventListener('mouseleave',()=>{ht=setTimeout(()=>{if(!editor.isActive)et.classList.remove('show')},400)});
addEventListener('keydown',e=>{if((e.key==='e'||e.key==='E')&&!e.target.isContentEditable)editor.toggleEditMode();
  if((e.ctrlKey||e.metaKey)&&e.key==='s'){e.preventDefault();editor.save()}});
"""

slides = "\n".join(
    f'<section class="slide {cls}{" active" if i == 0 else ""}" data-id="{sid}">{body}<div class="notes">{notes(sid)}</div></section>'
    for i, (sid, cls, body) in enumerate(S))
page = f"""<!DOCTYPE html>
<html lang="it"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Posa della testa e serie temporali</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500&family=Source+Serif+4:ital,wght@0,400;0,600;1,400&display=swap">
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
{BASE.read_text()}
{CSS}
</style></head>
<body>
<div class="edit-hotzone"></div><button class="edit-toggle" id="editToggle" title="Modifica (E)">Modifica</button>
<div class="deck-viewport"><main class="deck-stage" id="deckStage">
{slides}
</main></div>
<div id="notesPanel"></div><div id="counter"></div>
<script>{JS}</script>
</body></html>
"""
(HERE / "orale.html").write_text(page)
print(f"{len(S)} slides -> {HERE / 'orale.html'}")
