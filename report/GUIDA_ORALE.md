# Guida per l'orale

Guida di studio personale, in italiano. La fonte ufficiale resta `report/REPORT.md`: se un numero qui differisce, vale la relazione.
I numeri sono quelli dopo tutte le correzioni (27/11/2026).

**Come usarla.**
1. Leggi il quadro generale (parte 1) e impara il discorso di due minuti.
2. Per ogni passo leggi la scheda (parte 2): idea, teoria, numeri chiave, frase di verdetto.
3. Esercitati a fare alla lavagna le derivazioni della parte 3, senza guardare.
4. Rispondi a voce alle domande della parte 4 prima di leggere la risposta.
5. Rileggi la parte 5 (punti deboli): è meglio dirli tu che farteli trovare.

---

## Parte 1. Il quadro generale

### Il discorso di due minuti

> Il progetto confronta metodi numerici su una pipeline: dalla posa della testa all'indice di distrazione.
> **Progetto A** stima la posa (rotazione e traslazione, 6 incognite) da landmark 2D del volto: un problema PnP risolto con minimi quadrati
> non lineari. Confronto inizializzazione (DLT), passo lineare interno (Cholesky, QR, SVD), solutori (GN, LM, gradiente, CG, ADAM),
> perdite robuste, partenza a caldo e affidabilità della posa.
> **Progetto B** elabora la serie temporale degli angoli: passi irregolari, frame mancanti, filtro EMA già applicato. Confronto i
> solutori del sistema spline, l'interpolazione delle lacune, il filtro visto come ODE, i fit polinomiali locali, la quadratura
> dell'indice e Monte Carlo per la sua incertezza.
> Ogni confronto ha la stessa struttura: previsione teorica, esperimento a parità di condizioni, tabella e figura, verdetto che spiega
> gli scarti. Lavoro su dati sintetici con verità esatta, poi guardo cosa resta su dati reali senza verità.
> Il risultato principale: gli errori numerici sono piccoli rispetto agli effetti dei dati (lacune, che cosa si misura). Diversi
> vincitori attesi hanno perso, e lo riporto.

### Le tre fonti di dati e che cosa possono dimostrare

| Fonte | Verità | Uso | Cosa dimostra |
|---|---|---|---|
| Sintetici | esatta | A1–A7, B2–B6 | accuratezza, ma solo per il modello che li genera |
| Sigillum (97 sessioni, 3 persone, ~152 000 frame) | nessuna (solo etichette di scenario) | B1, B7 | statistiche reali di passi e lacune; separazione distratto/sicuro |
| Le nostre 6 riprese (2 partecipanti, 3 ciascuno, ~4 min) | nessuna posa vera; istruzioni con tempi | A8, B8 | accordo tra metodi, non accuratezza |

**Frase chiave:** "Sui dati reali misuro accordo, non accuratezza. MediaPipe usa gli stessi landmark e lo stesso volto canonico: se
siamo d'accordo, siamo coerenti, non necessariamente giusti."

### Il metodo di lavoro (domande probabili su questo)

- **Previsioni nel diario prima degli esperimenti.** Tre casi, da saper distinguere:
  1. A1–A6: scritte prima del codice, ma il diario non era ancora sotto git: la precedenza si basa solo sul diario. A2 sul rumore è
     scritta dopo i risultati, ed è dichiarato.
  2. Dalle correzioni di A in poi e per B1–B8: commit della previsione prima del codice (verificabile con `git log`). Alcune previsioni
     correttive erano già suggerite dai risultati dei revisori: marcate "seen".
  3. B8: due previsioni sullo sguardo scritte dopo aver visto in parte i dati durante il controllo delle riprese.
  Le correzioni dopo la revisione finale non hanno avuto un commit di previsioni separato.
- **Verdetti controllati dal codice.** Ogni affermazione è frase + numeri + controllo booleano. Limite: il controllo lo scrive chi scrive
  la frase, quindi protegge dalla deriva silenziosa, non da un'idea sbagliata.
- **Test e mutation testing.** 324 test. Mutazioni note: 97 su 98 rilevate (l'ultima è equivalente, non cambia il comportamento). Mutazioni
  casuali: 64–88%. Le tre gravi trovate dalla revisione finale non erano coperte da nessun test.
- **Revisioni indipendenti.** Cinque revisioni del codice più una della relazione, fatte da modelli AI su copie senza note. Ogni rilievo
  ricontrollato prima di agire.

> **Attenzione.** La sezione 2 della relazione (paragrafo *Independent reviews*) dice in modo esplicito che i revisori erano modelli AI,
> e che uno di loro era "of the same family as the author": da questo si deduce che anche l'autore è un modello AI, anche se non è
> scritto apertamente. Preparati a spiegare come hai lavorato tu e a commentare qualunque parte del codice e delle scelte: è la domanda
> più prevedibile di tutte.

---

## Parte 2. Schede per passo

### Il problema di A (da saper scrivere)

$\hat u_i(\theta) = \pi(K(R(\omega)X_i + t))$, $\pi(x,y,z) = (x/z, y/z)$; minimizzo $F = \tfrac12\|r\|^2$ con $r = (u_i - \hat u_i)$, 60 residui
(30 landmark) e 6 incognite. Jacobiano analitico; la derivata della rotazione usa il Jacobiano destro: $\partial(RX)/\partial\omega = -R[X]_\times J_r(\omega)$.

**Due idee che tornano sempre:**
1. Le colonne di J hanno unità diverse (radianti contro centimetri) → κ grezzo mescola geometria e unità → **scalare le colonne** prima
   di usare κ o σ_min.
2. Una posa è difficile per due motivi diversi: **geometria mal condizionata** (pochi punti, quasi allineati) o **residuo grande**
   (rumore, outlier, volto sbagliato). Non sono la stessa cosa.

### A1. Jacobiano contro differenze finite

- **Idea.** Non confronta metodi: verifica J, su cui si basano tutti gli altri passi.
- **Teoria.** Errore in avanti ≈ $Mh/2 + \varepsilon/h$ → $h^* \sim \sqrt\varepsilon \approx 1.5\times10^{-8}$, errore $\sim\sqrt\varepsilon$.
  Centrale ≈ $Ch^2 + \varepsilon/h$ → $h^* \sim \varepsilon^{1/3} \approx 6\times10^{-6}$, errore $\sim\varepsilon^{2/3}$.
- **Numeri.** Pendenze 1.000 e 2.000. Minimo in avanti $3.5\times10^{-8}$ a $h = 5.6\times10^{-8}$; centrale $6.5\times10^{-11}$ a $h = 10^{-5}$.
- **Dettaglio.** $(1-\cos t)/t^2$ in forma a mezzo angolo, $(t-\sin t)/t^3$ con serie di Taylor per $t < 0.3$: cancellazione.

### A2. DLT con e senza normalizzazione di Hartley

- **Idea.** Partenza lineare senza bisogno di partenza: $u \sim MX$, $M$ 3×4, vettore singolare destro minimo di $A$ ($2n\times12$).
- **Hartley.** Centrare e scalare: distanza media $\sqrt2$ nell'immagine, $\sqrt3$ nel modello 3D. Misura del condizionamento:
  $\sigma_1/\sigma_{11}$ (non $\sigma_{12}$, che è la soluzione e vale 0 senza rumore).
- **Numeri.** A 30 punti $\sigma_1/\sigma_{11}$ da $1.3\times10^4$ a 7.1. Rumore 1 px: 4.48° in entrambi i casi. A 100 punti e 2 px: 10.8 → 6.2°.
  Con 6 punti tutte le DLT falliscono (76–92°) mentre SQPnP fa 1.8°.
- **Verdetto.** Il condizionamento limita l'effetto dell'arrotondamento; il rumore di 1 px è 10 ordini più grande e passa dal problema,
  non dall'aritmetica. Normalizzare aiuta poco a 30 punti, di più a 100. La DLT è una partenza, non una stima.
- **Attenzione.** L'aspettativa "meno sensibile al rumore" è stata scritta dopo i risultati: dirlo.

### A3. Passo interno: equazioni normali, QR, SVD

- **Teoria.** $\kappa(J^\top J) = \kappa(J)^2$. Cholesky sulle normali: errore $\varepsilon\kappa^2$. QR/SVD: $\varepsilon\kappa + \varepsilon\kappa^2\|r\|/(\|J\|\|d\|)$.
  Con residuo grande anche QR mostra $\kappa^2$: è sensibilità del problema, non un difetto dell'algoritmo.
- **Numeri.** Pendenze a residuo nullo 1.98 / 0.93 / 0.92. Con residuo grande QR e SVD salgono a 1.86/1.87 **ma restano più accurati**
  (34 volte a κ = 10⁶): la previsione diceva che avrebbero perso il vantaggio, ed era sbagliata. Cholesky a κ = 10⁸: errore 0.155; a 10⁹
  si rompe nel 48% dei casi. Volto piatto che si allontana: κ grezzo 2×10⁸, κ scalato 3.7 → le unità da sole sono innocue.
  Pose realistiche: κ scalato ≈ 5, mediane entro 2×10⁻¹⁵.
- **Scelta.** Cholesky dentro GN/LM (il più economico, 19 µs contro 56 e 555), QR vicino a una vera degenerazione.

### A4. Solutori: GN, LM, gradiente, CG non lineare, ADAM

- **Teoria da sapere.** Hessiana vera $J^\top J + \sum r_i \nabla^2 r_i$. GN omette il secondo termine: a residuo nullo converge
  quadraticamente, altrimenti linearmente con un rapporto che cresce col residuo. LM: $(J^\top J + \lambda D^2)h = -J^\top r$, scala di
  Marquardt e aggiornamento di Nielsen. Primo ordine su variabili scalate, ricerca di linea di Wolfe forte. CG con riavvio ogni 6 passi.
- **Numeri.** Da 15°: GN e LM 5 iterazioni, 12 valutazioni; miglior primo ordine 152 (fattore 13, previsto 10). GD 199 iterazioni,
  ADAM 432. Ordini: GN 2.03; LM 1.14 (non 2!) → con λ diviso per 100 a ogni successo diventa 2.04. Rapporti GN con rumore 0.009 / 0.019 / 0.088.
  Bacino: da 150° LM 99%, CG-PR 100%, GN 19% (diverge).
- **Ablazioni.** Variabili grezze: GD 100% → 1%. FR senza riavvio da 150°: 99% → 47%. Arresto sul cambio relativo di F: GD si ferma a 4×10⁻³°.
- **Verdetto.** LM: costa come GN vicino alla soluzione e arriva lontano come i metodi con ricerca di linea. Perché ADAM funzioni con passo
  costante non è stato studiato: dirlo.
- **Domanda probabile.** "Perché LM ha ordine 1.14?" → λ scende al massimo di 3 volte per passo, quindi il termine $\lambda D^2$ cala solo
  geometricamente e il passo resta un po' smorzato; l'ablazione lo conferma.

### A5. Outlier: LS, Huber, Tukey con IRLS

- **Teoria.** $\min \sum\rho(\|r_i\|/s)$; pesi $w = \psi(z)/z$. Huber: $w = \min(1, c/z)$, $c = 1.345$. Tukey: $w = (1-(z/c)^2)^2$ per $z<c$,
  0 altrimenti, $c = 4.685$. Scala $s = 1.4826\cdot$mediana (consistente per gaussiane centrate: $1/\Phi^{-1}(0.75)$).
- **Convessità.** Huber è convessa **nel residuo**; il problema di posa non è convesso comunque (proiezione non lineare). Tukey aggiunge
  una perdita non convessa: la partenza conta ancora di più.
- **Numeri.** 5% sparsi: LS 4.91°, Huber 0.68, Tukey 0.64. 40% sparsi: Huber 1.96, Tukey 0.85. 30% raggruppati: Huber 14.0 (75% oltre 5°),
  Tukey 1.39 da 10°, 10.6 dalla DLT. RANSAC (riferimento) resta sotto 1°.
- **Costo.** Huber 3.1 volte le iterazioni LM di LS al 20% sparsi, ma con tolleranze interne diverse (IRLS: 5 iterazioni per passata,
  tol 10⁻⁶): vale per queste impostazioni.
- **Perché i raggruppati sono peggio.** I punti spostati sono coerenti tra loro e sembrano una posa plausibile.

### A6. Partenza: DLT, posa fissa, frame precedente

- **Numeri.** Iterazioni medie a 20°/s: precedente 4.46 contro DLT 4.85; a 600°/s: 5.91 contro 4.85 (prevista parità). Dopo lacune
  (tre da 8 frame per traiettoria): 7.0 contro 5.0, mai un fallimento. Tempi mediani: DLT 2.92 ms con la nostra SVD, 0.59 con LAPACK;
  precedente 0.46 ms.
- **Verdetto.** Il vantaggio di tempo viene soprattutto dalla nostra SVD lenta: vale per il nostro codice, non in generale.
  La posa fissa non fallisce mai, anche su 2000 frame difficili: riflette il bacino largo di LM.

### A7. Quando una posa è inaffidabile

- **Teoria.** Covarianza $C = s^2(J^\top J)^{-1}$; angolo di covarianza $\sqrt{\mathrm{tr}(J_r C_{\omega\omega} J_r^\top)}$ (RMS angolare).
  Per Huber: sandwich $M^{-1}BM^{-1}$ nella linearizzazione locale, con scala e soglia fisse. AUC = probabilità che una posa cattiva
  abbia punteggio più alto di una buona.
- **Numeri.** Senza outlier AUC 0.954 (LS); con il 20% sparsi LS 0.730, Huber 0.955; raggruppati Huber 0.963 ma calibrazione 2.00
  (la covarianza descrive dispersione, non bias). κ da soli: 0.737/0.725. Larghezza degli occhi: 0.623. Volto 10% più largo: AUC 0.885
  ma la soglia prende solo il 26% delle pose cattive.
- **Gershgorin.** Limite inferiore positivo nello 0% dei casi: risultato negativo. Potenze inverse: ~23 iterazioni, solo 1.1 volte più
  veloce della nostra SVD; LAPACK 70 volte più veloce di entrambi.
- **Verdetto.** Ordinare sì, soglia fissa no: una soglia non si trasferisce tra condizioni.

### A8. I metodi sulle nostre riprese

- **Calibrazione di Zhang.** Omografie con DLT normalizzata; forma chiusa da $B = K^{-\top}K^{-1}$ con i vincoli $h_1^\top B h_2 = 0$ e
  $h_1^\top B h_1 = h_2^\top B h_2$; poi LM congiunto (skew nullo, 5 coefficienti di distorsione). Focale 1449.7 px, uguale a OpenCV;
  foto escluse mediana 0.54 px, peggiore 1.51.
- **MediaPipe.** $R = C\hat R_{MP}C$ con $C = \mathrm{diag}(1,-1,-1)$, scala tolta con la radice cubica del determinante.
- **Numeri.** Yaw entro 5° da MediaPipe nel 100% dei frame puliti sotto 45°. Camera di default: yaw +0.41°, distanza ×1.23.
  Partenza precedente 6.18 iterazioni contro 7.47 (medie).
- **Due previsioni fallite.**
  1. Covarianza: deviazione dello yaw prevista 0.94° contro un jitter di 0.11° (stimato dalle differenze seconde, che non vedono le
     componenti lente). AR(1) non lo spiega (autocorrelazione −0.46; AR(1) non supera −0.5). Altri modelli correlati non sono esclusi.
  2. Fit robusti: nessuno sposta la posa di oltre 5°. **Non** dimostra che non ci siano landmark sbagliati.
- **Frase chiave.** "Senza posa vera non posso dire chi ha ragione; posso dire che A5 e A7 si basano su un modello di rumore che questi
  landmark non seguono."

### Il problema di B (da saper scrivere)

$D = \int g(\theta(t))\,dt$, $g(\theta) = \tfrac12\big(1+\tanh\frac{\sqrt{\theta^2+1}-20}{6}\big)$, riportato come $D/T$.
$g$ è un gradino liscio a 20°, arrotondato di 1° per non avere un angolo in zero. $D/T$ è la media di uno score continuo: **non** la
frazione esatta di tempo oltre 20° e **non** una misura validata di distrazione.

### B1. Come sono le serie registrate

- EMA salvata: $y_k = \alpha x_k + (1-\alpha)y_{k-1}$, $\alpha = 0.5$ → inversione $x_k = 2y_k - y_{k-1}$ (solo tra frame consecutivi).
- **Numeri.** Passo mediano 64 ms (48–79). Correlazione di passi consecutivi 0.45 (prevista quasi nulla). Lacune ≤ 0.25 s: 63% delle
  lacune ma 10% del tempo mancante; > 1 s: 11% delle lacune, 76% del tempo. Rumore yaw salvato/ricostruito 0.145/0.391 (rapporto
  mediano 2.58; teoria per rumore bianco 2.68). Frame senza testa: sicuro 15.7%, distratto 42.5%.
- **Il messaggio importante.** I frame mancanti dipendono dal comportamento: un indice che ignora le lacune sottostima la distrazione.

### B2. Sistema delle spline: Thomas, Jacobi, Gauss-Seidel, SOR

- **Teoria.** Diagonale $(h_{k-1}+h_k)/3$, extradiagonali $h_{k-1}/6$ e $h_k/6$: rapporto 1/2 → Gershgorin dà raggio di Jacobi ≤ 1/2,
  per qualunque spaziatura (estremi naturali). Thomas senza pivot è sicuro perché la matrice è strettamente dominante (anche not-a-knot).
  Per matrici tridiagonali $\rho_{GS} = \rho_J^2 = 1/4$; Young $\omega = 2/(1+\sqrt{1-\rho_J^2}) \approx 1.072$, $\rho_{SOR} = \omega-1 \approx 0.072$.
- **Numeri.** Iterazioni a 10⁻¹²: Jacobi 39 (previste ~40), GS 25 (previste ~20), SOR 21 (previste 11–13). GS riduce il residuo di 0.328
  per passo (uniforme), vicino al limite in norma infinito 1/3, sopra il raggio 1/4. Verifica: $\log 10^{-12}/\log 0.328 \approx 25$.
- **Perché.** Le matrici di iterazione non sono normali: a passi finiti il residuo può scendere più lentamente di quanto dice il raggio,
  che governa solo il tasso asintotico. Il limite in norma non fissa il rapporto (sui nodi irregolari: rapporto 0.327, limite 0.430).
- **Scelta.** Thomas: soluzione diretta, O(n), due passate. Gli iterativi sono una lezione sulla convergenza non normale.

### B3. Riempire le lacune

- **Teoria.** Errore di interpolazione $f^{(n+1)}(\xi)/(n+1)!\,\prod(x-x_i)$. Runge su nodi equispaziati; Chebyshev minimizza
  $\max|\prod|$. Newton aggiunge un nodo in O(n). Con rumore il polinomio passa per il rumore e il grado alto lo amplifica (costante di Lebesgue).
- **Numeri.** Rumore 0.4°, lacuna 0.4 s: lineare 0.43, cubica 0.67, spline 0.80, grado 7 2.02. Ma al 95° percentile la cubica vince
  (2.31 contro 2.80). Senza rumore vincono i gradi alti. Oltre 1 s tutti sbagliano di gradi.
- **Verdetto non previsto.** Il lineare vince in mediana con rumore realistico. Lacune oltre ~1 s non vanno riempite.

### B4a. L'EMA come ODE

- **Teoria (da fare alla lavagna).** $\tau y' = x - y$. Eulero implicito: $y_k = y_{k-1} + \frac h\tau(x_k - y_k)$ →
  $\alpha = h/(\tau+h)$; con $\alpha = 0.5$ → $\tau = h = 64$ ms. Lettura esatta a ingresso costante: $\alpha = 1-e^{-h/\tau}$ → $\tau = h/\ln2 = 92$ ms.
- **Stabilità** su $y' = -y/\tau$, $z = h/\tau$: Eulero esplicito $R = 1-z$ (stabile fino a 2), Heun $1-z+z^2/2$ (2), RK4 (≈2.79),
  AB2 a passo costante (1). Implicito ed esatto sempre.
- **Numeri.** Buco di 1 s: $z \approx 11$, un solo passo instabile. Primo output: Eulero 7.8°, Heun 40°, RK4 368°. Poi l'errore decade.
- **Previsione sbagliata.** "Esplodono": no, un passo fuori dalla regione di stabilità è un errore amplificato, non una sequenza.
- **Scelta.** Formula esatta con ingresso lineare: stabile e del secondo ordine (RK4 scende a ordine 2 perché il dato tra i campioni è
  solo lineare: il metodo non può essere più accurato dei dati).

### B4b. Fit polinomiali locali contro EMA

- **Teoria.** Rumore in uscita da un filtro lineare: $\sigma\sqrt{\sum w_i^2}$. EMA stazionaria: $\sqrt{\alpha/(2-\alpha)} = 0.577$ per α = 0.5.
  Vandermonde con tempo grezzo: κ fino a 10²⁴ → centrare **e scalare** il tempo, anche con QR.
- **Numeri.** EMA: errore 0.98°, rumore residuo 0.58, ritardo 58 ms. Centrato grado 2 su 0.4 s: 0.26°, rumore 0.62, ritardo 0 ma output
  0.2 s dopo. L'EMA toglie più rumore ma sbaglia di più: il suo errore è soprattutto ritardo.
- **Attenzione.** Il "ritardo" è lo spostamento che allinea meglio, non la latenza di disponibilità. Finestre corte hanno poca copertura
  (0.2 s centrato: output sull'11% dei campioni).

### B5. L'indice come integrale

- **Teoria.**
  - Trapezio: ordine 2; Eulero-Maclaurin $T_h - I = \frac{h^2}{12}[f'(b)-f'(a)] + O(h^4)$.
  - Simpson su passi disuguali: esatto fino al grado 2, il termine cubico non si cancella ($\propto (a+b)^3(a-b)$) → ordine globale 3;
    su passi uguali torna 4.
  - Romberg: estrapolazione di Richardson sui trapezi; serve regolarità; sulla spline ($C^2$ ai nodi) gli ordini calano (5.5 → 3.1).
  - Simpson adattivo: stima $|S_2-S_1|/15$ (da $2^4-1$).
- **La lezione principale (domanda quasi certa).** Simpson adattivo, partito sull'intero intervallo, in un trial ha preso cinque punti
  tutti su tratti piatti: il test locale è passato subito e un picco intero non è mai stato campionato (0.24% invece di 19.1%). Una stima
  locale non è una garanzia globale: vede solo quello che campiona. Correzione: partire da ogni nodo della spline.
- **Numeri.** Le quattro regole concordano entro 0.023 punti (mediana) a rumore 0.4°. Lacune legate al comportamento: ignorarle −7.1 punti,
  riempimento lineare −1.0 (singoli trial da −5.4 a +1.4), contarle come "via" +7.2.
- **Sensibilità.** Con lacune indipendenti dallo yaw, ignorarle è quasi senza bias (+0.14): la classifica dipende dalla legge assunta.
- **Verdetto.** Trapezio sui campioni; lo sforzo va sulle lacune, non sulla quadratura.

### B6. Incertezza: Monte Carlo, antitetiche, quasi-Monte Carlo

- **Teoria.** MC: varianza Var(f)/N, errore $N^{-1/2}$. Antitetiche, a parità di valutazioni: $\mathrm{Var}(f)(1+\rho)/N$ con
  $\rho = \mathrm{corr}(f(Z), f(-Z))$; per $f$ quasi lineare $\rho \approx -1$ → guadagno enorme; per $f$ pari $\rho = 1$ → varianza doppia.
  QMC: discrepanza $\sim(\log N)^d/N$; Halton randomizzato con shift di Cranley-Patterson; sequenze scramblate.
- **Numeri.** Pendenze MC −0.51/−0.49. Antitetiche: guadagno 282 in MSE sulla media (~17 in RMS), 1.1 sulla probabilità. Nostro Halton:
  MSE 12.5 volte peggiore (≈3.5 in RMS). Halton scramblato 5.8, Sobol scramblato 2937.
- **Due punti da dire.** (1) La media di D/T è una somma di integrali unidimensionali: si potrebbe calcolare con quadratura
  deterministica; è comunque un banco di prova per i campionatori. (2) La "probabilità sopra il livello" è sopra il 90° percentile, 10%
  per costruzione: un benchmark, non un tasso di falsi allarmi.
- **Correzione storica.** Il primo verdetto diceva "QMC non serve in 148 dimensioni": sbagliato, falliva la nostra costruzione con un solo shift.

### B7. L'indice sulle sessioni Sigillum

- **Disegno.** Run = tratto continuo di un'etichetta ≥ 5 s; 266 sicuri, 120 distratti, 3 soggetti. Soglia scelta su due soggetti e
  provata sul terzo (balanced accuracy).
- **Numeri.** Solo yaw: AUC 0.53–0.55 (prevista 0.6–0.75). Mancanti come "via": 0.609 (prevista > 0.8); sui run comuni 0.548.
  Quota di frame mancanti da sola: 0.665. Con il pitch (esplorativo): 0.665. Simpson contro trapezio: AUC cambia al massimo di 0.0004.
- **Verdetto.** Le varianti numeriche non decidono nulla; decide che cosa si misura (pitch, regola per i mancanti). Tre soggetti: test debole.

### B8. Testa e occhi sulle nostre riprese

- **Metodo.** Rapporto dell'iride tra gli angoli dell'occhio (orizzontale) e tra le palpebre (verticale), mappato in angolo con una retta
  fittata sui primi nove bersagli; gli ultimi nove (4 minuti dopo) danno l'errore fuori campione. 54 tratti (24 cue telefono, 30 uso naturale).
- **Numeri.** Yaw 0.808; yaw + pitch 0.879; testa + entrambi gli occhi 0.996 per istruzioni, 0.955 per frame. Solo occhi orizzontali
  0.786 (peggiora!), solo verticali 0.958. Correlazione orizzontale 0.93–0.99, verticale 0.11–0.72.
- **Disclosure.** Due previsioni viste in parte; correzione degli assi dopo la revisione finale (yaw e pitch erano sottratti sugli assi
  sbagliati).
- **Verdetto.** Dimostrazione su due persone con cue istruiti, non validazione. 54 tratti non sono 54 persone, e non sono indipendenti.

---

## Parte 3. Derivazioni da saper fare alla lavagna

1. **Passo ottimo delle differenze finite** (A1): somma di troncamento e arrotondamento, derivare e uguagliare a zero.
2. **κ(JᵀJ) = κ(J)²** (A3): con la SVD $J = U\Sigma V^\top$, $J^\top J = V\Sigma^2V^\top$.
3. **GN quadratico a residuo nullo, lineare altrimenti** (A4): Hessiana vera contro approssimazione di GN.
4. **Pesi IRLS** (A5): da $\min\sum\rho(r_i)$ a $\sum\psi(r_i)\nabla r_i = 0$ a minimi quadrati pesati con $w = \psi(r)/r$.
5. **Covarianza dei minimi quadrati** (A7): $\delta\theta \approx -(J^\top J)^{-1}J^\top\delta u$ → $C = \sigma^2(J^\top J)^{-1}$.
6. **Gershgorin** (A7, B2): ogni autovalore sta in un disco $|\lambda - a_{ii}| \le \sum_{j\ne i}|a_{ij}|$.
7. **Raggio di Jacobi ≤ 1/2 per la spline** (B2) e formula di Young.
8. **EMA = Eulero implicito** (B4a) e lettura esatta $\tau = h/\ln 2$.
9. **Regioni di stabilità** di Eulero, Heun, RK4 sull'asse reale negativo (B4a).
10. **Rumore dell'EMA** (B4b): $\mathrm{Var}(y) = \sigma^2\alpha^2\sum(1-\alpha)^{2k} = \sigma^2\alpha/(2-\alpha)$.
11. **Rapporto 6/√5 = 2.68** (B1): differenze seconde di $x$ (varianza $6\sigma^2$) contro quelle dell'EMA ($5\sigma^2/6$ per α = 1/2).
12. **Eulero-Maclaurin per il trapezio** e perché Simpson su passi disuguali ha ordine 3 (B5).
13. **Varianza delle antitetiche** (B6): $\mathrm{Var}\big(\tfrac{f(Z)+f(-Z)}2\big) = \tfrac{\mathrm{Var} f}{2}(1+\rho)$.
14. **Vincoli di Zhang** (A8): $H \propto K[r_1\ r_2\ t]$ e ortonormalità di $r_1, r_2$.

---

## Parte 4. Domande probabili, con traccia di risposta

### Sul metodo e sull'insieme

1. **Che cosa è validato con una verità indipendente e che cosa è solo accordo?** Sintetici: accuratezza (solo per quel modello).
   OpenCV/LAPACK: correttezza dell'implementazione, non del modello. MediaPipe: coerenza (stessi landmark, stesso volto). Istruzioni ed
   etichette: cosa è stato chiesto, non cosa è successo. Due stime concordi possono essere entrambe sbagliate.
2. **Condizionamento, stabilità e incertezza sono la stessa cosa?** No. Condizionamento: proprietà del problema (Hartley, scalatura).
   Stabilità: proprietà dell'algoritmo (le equazioni normali quadrano κ, QR no). Incertezza: proprietà dei dati (la covarianza è giusta
   solo se lo è il modello di rumore; non vede il bias).
3. **Quale parte era davvero prevista prima, e dove si vede?** I tre casi della parte 1; `git log` per i commit delle previsioni;
   marcature "seen" nel diario.
4. **Quale risultato resta cambiando persona, camera, protocollo?** Le conclusioni sintetiche (metodi). Sui dati reali, niente si
   generalizza con 2–3 persone; la calibrazione va rifatta per ogni camera.
5. **Perché tante scelte "da manuale" hanno perso?** Perché il manuale assume ipotesi che qui non valgono: rumore (B3), matrici non
   normali (B2), un solo passo instabile (B4a), bacino molto più largo (A4).

### Su A

6. **Perché GN, LM e il primo ordine hanno ordini e costi diversi?** Residuo nullo/non nullo, smorzamento di LM, ricerca di linea e
   riavvio per CG, arresto sul gradiente scalato. Le valutazioni di r e J non costano uguale: conto, non tempo.
7. **Huber rende convesso il problema?** No: convessa nel residuo, ma la posa entra in modo non lineare.
8. **Quale sandwich usate?** Locale, con scala e soglia fisse, senza le derivate seconde dei residui; B assume score indipendenti con
   covarianza comune isotropa.
9. **Perché 0.94 contro 0.11 non valida l'incertezza della posa? Avete escluso ogni rumore correlato?** La covarianza prevede la
   dispersione sotto un modello; il jitter dalle differenze seconde non vede componenti lente né bias. AR(1) escluso, altri modelli no.
10. **Perché scalare le colonne di J?** Unità diverse: κ grezzo cambia con l'unità di misura senza che il problema cambi (A3: 2×10⁸
    contro 3.7).

### Su B

11. **Perché 25 iterazioni se il raggio è 1/4? Il fattore è sempre 1/3?** Non normalità; il raggio è asintotico; 1/3 è un limite in
    norma sul caso uniforme, non una legge (irregolare: 0.327 con limite 0.430).
12. **Perché Simpson perde l'ordine su passi disuguali?** Il termine cubico non si cancella; ordine globale 3 (e 4 su passi uguali).
13. **Come può Simpson adattivo sbagliare così tanto rispettando il criterio?** Trial 50: cinque punti sui tratti piatti, test locale
    soddisfatto, picco mai visto. Partizione ai nodi come rimedio, non come certificato.
14. **Che cosa significa il bias delle lacune?** Se le lacune dipendono dal comportamento, ignorarle sottostima; se sono indipendenti,
    no. La conclusione viene dalla legge generativa assunta: per questo c'è il test di sensibilità.
15. **Perché Monte Carlo in 148 dimensioni se la media è separabile? Che cosa significa guadagno 2937?** Somma di integrali 1D; il
    guadagno è un rapporto di MSE (in RMS ≈ 54); la probabilità non è separabile.
16. **Qual è l'unità statistica in B7 e come scegliete la soglia?** Il run (≥ 5 s); soglia su due soggetti, prova sul terzo;
    pitch esplorativo; tre persone, nessun video.
17. **Che relazione c'è tra EMA, ODE e segnale campionato irregolarmente?** Le due letture di α, stabilità a passo costante, AB2 a
    passo variabile dipende dal rapporto dei passi, ritardo apparente contro attesa della finestra centrata.

---

## Parte 5. Punti deboli da ammettere (prima che te li chiedano)

1. **Nessuna posa vera sui dati reali.** A8 e B8 misurano accordo, non accuratezza.
2. **Poche persone.** 3 in Sigillum, 2 nelle riprese: dimostrazioni, non stime.
3. **Previsioni.** Per A1–A6 la precedenza si basa solo sul diario; alcune previsioni correttive erano già suggerite dai revisori;
   due previsioni di B8 viste in parte.
4. **Modelli sintetici scelti da noi.** B5 mostra quanto una conclusione può dipendere dalla legge delle lacune.
5. **Propagazione completa non fatta.** Landmark → posa → indice non è stato misurato in un'unica catena (B6 propaga il rumore degli angoli).
6. **Tempi in Python.** Il confronto onesto è sul numero di valutazioni.
7. **Non coperto.** Reti neurali e PINN; Newton completo; LU densa con pivot non confrontata.

---

## Glossario minimo (italiano → termine della relazione)

| Italiano | Relazione |
|---|---|
| posa | pose |
| residuo | residual |
| numero di condizionamento | condition number, κ |
| matrice di iterazione | iteration matrix |
| raggio spettrale | spectral radius |
| lacuna, buco | gap, hole |
| ritardo | delay, lag |
| passata IRLS | IRLS pass |
| bacino di convergenza | basin |
| errore fuori campione | held-out error |
| campionamento antitetico | antithetic variates |
| sequenza a bassa discrepanza | quasi-random / low-discrepancy sequence |
