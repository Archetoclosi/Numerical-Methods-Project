# Esposizione orale

Discorso da abbinare alle 18 slide (`orale.html` / `orale.pptx`), una sezione per slide, nello stesso ordine.
Il testo è scritto per essere detto a voce: frasi brevi, un'idea alla volta. Non va imparato a memoria: serve a sapere
cosa dire e in che ordine. Sotto alcune slide c'è un riquadro **Se chiede** con la risposta breve alla domanda più probabile.

Durata: circa 17–18 minuti a ritmo tranquillo. Se il tempo è poco, i punti marcati *(si può saltare)* si tolgono senza perdere il filo.

---

## Slide 1. Posa della testa e serie temporali (≈ 30 s)

Buongiorno. Il mio progetto è un confronto di metodi numerici lungo una catena di elaborazione che parte dal volto di una persona,
ripreso da una camera, e arriva a un indice di distrazione.

La parte importante, come chiede il corso, sono i confronti tra metodi; l'applicazione è il contesto che li rende concreti.

Vi racconto prima il problema e come ho lavorato, poi alcuni confronti scelti del progetto A e del progetto B, e infine le lezioni
che ne ho tratto e i limiti del lavoro.

---

## Slide 2. Dal volto a un indice di distrazione (≈ 1 min)

Il punto di partenza è la proposta del corso: una camera guarda chi guida, si stima dove punta la testa, e da questa stima si
ricava una misura di distrazione.

Dietro ci sono due problemi numerici di natura molto diversa. Il primo lavora su un singolo fotogramma: dati i punti del volto
trovati nell'immagine, trovare la posa della testa, cioè come è ruotata e dove si trova. Il secondo lavora sulla serie di angoli
nel tempo: ripulirla, riempire i buchi, e integrarla in un indice.

Per questo ho diviso il lavoro in due progetti, che condividono dati e strumenti ma usano parti diverse del programma.

Lo dico subito: non ho validato un sistema per la guida. Ho confrontato metodi numerici su questo problema.

---

## Slide 3. Due progetti, due parti del programma (≈ 1 min)

Il progetto A risolve la posa da un fotogramma. È un problema chiamato PnP, *perspective-n-point*: ho 30 punti del volto
nell'immagine e un modello 3D del volto, e cerco la rotazione e la traslazione che li fanno combaciare. Sono sei incognite, e si
risolve con i minimi quadrati non lineari.

I confronti seguono l'ordine in cui un solutore ne ha bisogno: da dove parto, come risolvo il passo lineare interno, quale metodo
iterativo uso, cosa faccio con i punti sbagliati, come sfrutto il fotogramma precedente, e quando non mi fido della posa.

Il progetto B lavora sulla serie degli angoli. Ha tre caratteristiche che i metodi da manuale non assumono: passi irregolari,
frame mancanti a gruppi, e un filtro già applicato. I confronti riguardano il sistema delle spline, l'interpolazione delle lacune,
il filtro visto come equazione differenziale, la quadratura dell'indice e il Monte Carlo per la sua incertezza.

In tutto sono circa quaranta metodi, scritti da zero. Le librerie, come LAPACK o OpenCV, le ho usate solo come riferimento per
controllare i risultati.

---

## Slide 4. Tre fonti di dati, tre tipi di verità (≈ 1 min)

Questa slide serve a chiarire che cosa posso affermare e che cosa no.

I dati sintetici sono la fonte principale, perché sono gli unici in cui conosco la verità esatta: lì posso misurare l'accuratezza,
anche se vale solo per il modello che ho usato per generarli.

Le sessioni Sigillum sono 97 registrazioni reali di tre persone. Però contengono solo angoli già filtrati ed etichette di
scenario: dicono che cosa era stato chiesto alla persona, non che cosa ha fatto in ogni istante.

Infine ci sono sei riprese fatte apposta, con due partecipanti, con la webcam calibrata. Qui ho i punti del volto completi, ma
non ho la posa vera.

Quindi, la frase da ricordare è quella in basso: sui dati reali misuro accordo tra metodi, non accuratezza.

> **Se chiede** "Come sai che la posa è giusta?" — Sui sintetici lo misuro. Sulle riprese confronto con MediaPipe, che però usa gli
> stessi punti e lo stesso modello di volto: è coerenza, non una prova di accuratezza. Il dataset con la verità (BIWI) non era disponibile.

---

## Slide 5. Ogni confronto ha la stessa struttura (≈ 1 min 15 s)

Il metodo di lavoro è sempre lo stesso, in quattro passi.

Primo: prima di fare l'esperimento scrivo nel diario che cosa mi aspetto dalla teoria, e perché.
Secondo: faccio l'esperimento alle stesse condizioni per tutti i metodi: stessi problemi, stesse partenze, stessa regola di arresto.
Terzo: riporto i risultati con una figura e una tabella, usando mediane e quantili su molte prove.
Quarto: il verdetto dice quale metodo, in quali condizioni e perché; e se il risultato è diverso dalla previsione, spiego lo scarto.
Anche quando il favorito perde, lo riporto.

Per evitare errori ho usato tre controlli. I test sono 324, e li ho messi alla prova inserendo apposta degli errori nel codice per
vedere se li trovavano. Ogni affermazione nei verdetti è controllata dal codice sui numeri, così se un numero cambia me ne accorgo.
E il progetto è stato rivisto sei volte da revisori indipendenti, modelli AI di frontiera a cui davo una copia del progetto:
ogni revisione ha trovato errori veri, che ho verificato, corretto e riportato nella relazione.

Una precisazione onesta: per i primi passi del progetto A la data delle previsioni risulta solo dal diario; dopo, le salvavo in git
prima del codice, quindi l'ordine è verificabile. E due previsioni del passo B8 le ho scritte dopo aver visto parte dei dati. Lo
dichiaro nella relazione.

---

## Slide 6. Progetto A: la posa da 30 punti (≈ 1 min)

Il modello è questo: prendo i punti 3D del volto, li ruoto, li traslo e li proietto con la matrice della camera. Cerco la rotazione
ω e la traslazione t che rendono minima la distanza tra i punti osservati e quelli proiettati. Sono 60 residui e 6 incognite, e lo
risolvo per ogni fotogramma.

Due idee tornano in tutto il progetto A.

La prima: le colonne del Jacobiano hanno unità diverse, radianti per la rotazione e centimetri per la traslazione. Se calcolo il
numero di condizionamento così com'è, misura le unità e non la geometria. Per esempio, un volto che si allontana ha condizionamento
2 per 10 alla 8 sulle colonne grezze, ma solo 3,7 dopo averle scalate: il problema non è davvero difficile.

La seconda: una posa può essere difficile per due motivi diversi. O la geometria è cattiva, cioè pochi punti o quasi allineati;
oppure il residuo è grande, per rumore, punti sbagliati o un volto diverso dal modello. Sono cose diverse, e i passi le separano.

---

## Slide 7. Il progetto A in sette domande (≈ 1 min)

Qui c'è la mappa del progetto A: una domanda per passo e la risposta trovata sui dati sintetici. Ne commento due.

*(si può saltare)* Nel passo A2, la normalizzazione di Hartley migliora molto il condizionamento, da 10 alla 4 a 7. Ma la posa con
rumore non migliora: il rumore di un pixel è enormemente più grande dell'errore di arrotondamento, e passa dal problema, non
dall'aritmetica.

Nel passo A3 avevo previsto che, con residuo grande, QR e SVD avrebbero perso il loro vantaggio su Cholesky. Hanno perso la
pendenza, ma non il vantaggio: restano 34 volte più accurati. Alle pose realistiche però Cholesky basta ed è il più economico.

Il passo A4, i solutori, lo vediamo nella prossima slide.

---

## Slide 8. A4. Levenberg-Marquardt arriva molto più lontano del previsto (≈ 1 min 30 s)

Questo è il confronto centrale del progetto A: sei solutori, stessa funzione, stessa regola di arresto, stesse partenze.

Vicino alla soluzione Gauss-Newton e Levenberg-Marquardt costano uguale: 12 valutazioni, contro 152 del miglior metodo del primo
ordine. Questo era previsto.

Le sorprese sono due. La prima è il bacino di convergenza, che vedete nel grafico: avevo previsto che nessun metodo fosse
affidabile oltre 90 gradi di errore iniziale. Invece da 150 gradi Levenberg-Marquardt riesce nel 99% dei casi e il gradiente
coniugato nel 100%, mentre Gauss-Newton crolla al 19%, perché diverge.

La seconda è l'ordine di convergenza di Levenberg-Marquardt: 1,14 invece di 2. Il motivo è che il suo parametro di smorzamento
scende al massimo di un fattore 3 per passo, quindi il passo resta sempre un po' smorzato. Per verificarlo l'ho fatto scendere di un
fattore 100: l'ordine torna 2,04. Questo conferma la spiegazione.

La scelta quindi è Levenberg-Marquardt: costa come Gauss-Newton da vicino e arriva lontano come i metodi con ricerca di linea.

> **Se chiede** "Perché Gauss-Newton è lineare con il rumore?" — Gauss-Newton trascura la parte dell'Hessiana con le derivate seconde
> dei residui. A residuo nullo quella parte sparisce e la convergenza è quadratica; con residuo diverso da zero no, e il rapporto di
> convergenza cresce con il residuo (0,009, 0,019, 0,088 nei miei esperimenti).

---

## Slide 9. A8. Sulle riprese, due motivazioni sintetiche non si vedono (≈ 1 min 30 s)

Il passo A8 porta i metodi sulle riprese reali. Prima ho calibrato la webcam con la mia implementazione del metodo di Zhang: la
focale viene 1449,7 pixel, identica a quella di OpenCV.

Il grafico mostra lo yaw di una ripresa: il mio fit contro quello di MediaPipe, e sotto la differenza. Sui fotogrammi puliti sotto i
45 gradi stanno entro 5 gradi nel 100% dei casi. Ma, come dicevo, non è una validazione: usano gli stessi punti.

Due previsioni sono fallite, e sono interessanti.

La prima: la covarianza della posa, che sui dati sintetici funzionava bene, qui prevede una variazione dello yaw di 0,94 gradi a
testa ferma, mentre quella osservata da un fotogramma all'altro è 0,11. Un rumore correlato del tipo più semplice, AR(1), non spiega
questa differenza.

La seconda: con la mano o il telefono davanti al volto mi aspettavo che le perdite robuste spostassero la posa. Non succede mai:
nessun fit robusto la sposta di più di 5 gradi. Questo non dimostra che non ci siano punti sbagliati, ma l'effetto che avevo simulato
non compare.

La conclusione è che i passi A5 e A7 si basano su un modello di rumore che questi punti reali non seguono. E senza una posa vera non
posso dire quale fit sia quello giusto.

---

## Slide 10. Progetto B: dagli angoli all'indice (≈ 1 min)

Passo al progetto B. Il prodotto finale è un indice: la media, nella finestra di tempo, di una funzione g dell'angolo. La g vale
circa zero sotto i 20 gradi e circa uno sopra, con una transizione liscia. Non è esattamente la frazione di tempo oltre 20 gradi, ed
è un punteggio, non una misura validata di distrazione.

Le tre caratteristiche della serie vengono dalla misura delle sessioni reali.
I passi sono irregolari: mediana 64 millisecondi, e passi consecutivi correlati.
I frame mancano a gruppi, e soprattutto mancano molto di più quando la persona è distratta: 42,5% contro 15,7%. Questo è il punto più
importante di tutto il progetto B, perché vuol dire che come tratto i buchi decide l'indice più di qualunque regola numerica.
Infine gli angoli salvati sono già passati per un filtro, una media mobile esponenziale.

---

## Slide 11. Il progetto B in sette domande (≈ 1 min)

Anche qui la mappa, una riga per passo. Commento due punti.

Nel passo B2, il sistema delle spline è diagonalmente dominante, quindi l'algoritmo di Thomas, senza pivoting, è sicuro e costa O(n).
Gauss-Seidel avrebbe dovuto ridurre il residuo di un quarto a ogni passo, cioè il raggio spettrale; invece lo riduce di circa un
terzo. Il motivo è che la matrice di iterazione non è normale: il raggio spettrale descrive solo il comportamento asintotico. Per
questo SOR fa risparmiare il 16% delle iterazioni, non la metà.

*(si può saltare)* Nel passo B4a ho letto il filtro esponenziale come un metodo per un'equazione differenziale: è esattamente Eulero
implicito. Avevo previsto che i metodi espliciti esplodessero dopo un buco nei dati; invece un buco è un solo passo fuori dalla regione
di stabilità, quindi un errore amplificato una volta, che poi si smorza.

---

## Slide 12. B3. Con il rumore, il lineare batte le spline (≈ 1 min 15 s)

La domanda è: per riempire un buco breve, quale interpolazione sbaglia meno?

Da manuale vincono i metodi di ordine alto, e senza rumore è vero: lo vedete nel grafico a sinistra.

Ma con il rumore realistico misurato sui dati, 0,4 gradi, è l'interpolazione lineare ad avere l'errore mediano più basso, a ogni durata:
per esempio 0,43 gradi contro 0,80 della spline. Il motivo è semplice: un interpolante passa esattamente per i campioni, quindi anche
per il loro rumore, e più è alto il grado più lo amplifica. Il lineare è quello che lo amplifica di meno.

Due precisazioni: nei casi peggiori, cioè guardando il 95° percentile, vince la cubica. E oltre circa un secondo tutti sbagliano di
gradi, perché i movimenti dentro il buco non lasciano traccia: quei buchi non vanno riempiti.

---

## Slide 13. B5. Simpson adattivo ha saltato un picco intero (≈ 1 min 30 s)

Questo passo confronta le regole di quadratura per calcolare l'indice: trapezio, Simpson, Romberg e Simpson adattivo. Gli ordini di
convergenza escono come dice la teoria.

L'episodio da raccontare è un errore trovato dalla revisione finale. In una prova, Simpson adattivo, partito sull'intero intervallo,
ha preso i primi cinque punti tutti su tratti piatti della funzione. La stima dell'errore era piccola, il test passava subito, e un
picco intero non è mai stato campionato: l'indice veniva 0,24% invece di 19,1%.

La lezione è che una stima locale dell'errore non è una garanzia globale: vede solo quello che campiona. L'ho corretto facendo
ripartire il metodo da ogni nodo della spline.

Dopo la correzione le quattro regole concordano entro 0,02 punti. Invece il modo di trattare i buchi sposta l'indice di 7 punti.
Quindi la scelta è il trapezio, il più semplice, e lo sforzo va messo sui buchi, non sulla quadratura.

> **Se chiede** "Questo vale sempre?" — No: dipende da come ho generato i buchi. Se i buchi sono indipendenti da dove guarda la persona,
> ignorarli non introduce errore sistematico. Per questo ho fatto un test con tre leggi diverse.

---

## Slide 14. Sui dati reali conta che cosa si misura, non il metodo (≈ 1 min 30 s)

L'ultima domanda di B è la più pratica: l'indice separa davvero i momenti distratti da quelli tranquilli?

Uso l'AUC, che è la probabilità che un tratto distratto abbia un punteggio più alto di un tratto tranquillo: 0,5 è il caso, 1 è perfetto.

Sulle sessioni Sigillum, con il solo yaw, l'AUC è 0,53–0,55: quasi il caso. Le persone guardavano il telefono verso il basso, non di
lato. Contare i frame mancanti come distrazione porta a 0,61, e la quota di frame mancanti da sola arriva a 0,665. Cambiare la regola
di quadratura sposta l'AUC di meno di un millesimo.

Sulle riprese, dove ho anche il pitch e la direzione degli occhi, la separazione sale: 0,81 con lo yaw, 0,88 con yaw e pitch, e 0,996
aggiungendo gli occhi. Una curiosità: la direzione orizzontale degli occhi da sola peggiora, quella verticale migliora.

Ma attenzione ai limiti: sono due persone, con istruzioni e non comportamento spontaneo. È una dimostrazione, non una validazione.

---

## Slide 15. Tre lezioni (≈ 1 min)

Riassumo in tre lezioni.

Prima: i vincitori attesi hanno perso, e in modo istruttivo. Ogni volta lo scarto si spiega con un'ipotesi della teoria che qui non
valeva: il rumore, le matrici non normali, un solo passo instabile invece di molti.

Seconda: un confronto vale quanto il modello su cui è fatto. Sui sintetici le conclusioni sono forti, ma solo dentro il loro modello;
sulle riprese le motivazioni di perdite robuste e covarianza non si vedono, e in B5 la classifica cambia con la legge dei buchi.

Terza: in queste prove gli errori numerici sono piccoli rispetto a quelli che vengono dai dati. Le regole di quadratura concordano
entro centesimi di punto, mentre i buchi e la scelta di che cosa misurare spostano l'indice di punti interi. Non ho misurato la catena
completa in un colpo solo: questa conclusione viene dalle prove separate.

---

## Slide 16. Limiti (≈ 45 s)

Preferisco dire io i limiti principali.

Non ho una posa vera sui dati reali, quindi lì misuro solo accordo. Le persone sono poche, tre e due, quindi i risultati reali sono
dimostrazioni, non stime valide per tutti. Per i primi passi del progetto A la precedenza delle previsioni risulta solo dal diario.
I modelli sintetici di rumore e di buchi li ho scelti io. La propagazione completa, dai punti del volto fino all'indice, non l'ho
misurata. E i tempi sono di codice Python, quindi il confronto onesto è sul numero di valutazioni, non sui millisecondi.

---

## Slide 17. Le scelte, alla fine (≈ 45 s)

In conclusione, le scelte che escono dai confronti.

Per il progetto A: Levenberg-Marquardt, partendo dal fotogramma precedente o dalla DLT normalizzata; Cholesky per il passo interno
alle pose realistiche; Tukey da una buona partenza se ci sono outlier, altrimenti Huber.

Per il progetto B: Thomas per le spline, interpolazione lineare per i buchi brevi, il filtro calcolato con la formula esatta della sua
equazione, il trapezio per l'indice, e variabili antitetiche o Sobol per stimarne la media.

Ognuna di queste scelte vale nelle condizioni che ho provato. E sui dati reali, più del metodo numerico, decide che cosa si misura.

---

## Slide 18. Grazie per l'attenzione (≈ 15 s)

Grazie per l'attenzione. Sono a disposizione per le domande.

*Se c'è silenzio, proponi tu un punto da approfondire:* "Se vuole posso approfondire perché Levenberg-Marquardt ha ordine 1,14, oppure
l'errore di Simpson adattivo."
