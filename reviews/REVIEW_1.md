# Revisione indipendente del Progetto A

**In una frase.** Le formule e il codice numerico sono corretti in tutto ciò che ho ricalcolato; i problemi stanno nel disegno di alcuni esperimenti
(soprattutto A7, poi A5, A6 e un pezzo di A4), in frasi più forti dei dati e in test che non difendono il codice da errori importanti.

**Come ho lavorato.** Ho letto il codice prima dei verdetti. Ho rilanciato tutto in una copia (`review-internal-work/run`) e scritto script in
`review-internal-work/s` (`t1.py` ... `t16.py`) e `mut.py`. I file originali non sono stati toccati (verificato con `diff -r`).
"Riprodotto" vuol dire che ho eseguito un comando e riporto l'output; "sospettato" che è solo un ragionamento.
Ogni comando `tN.py` si lancia da `review-internal-work/s` con `../../review-internal/.venv/bin/python tN.py`.

---

## Problemi

### 1. A7: la soglia consigliata scarta tutte le pose buone quando ci sono outlier. SERIO. Riprodotto
`nmproj/experiments/a7.py:127,159,166`; `results/A7/report.json`; `DIARY.md`, "A7 done" e "Consequences for the proposal".

Il verdetto dice: "covariance above 2.5 degrees catches 100.0% and rejects 29%" e conclude "Covariance angle for the reliability test".
Il 29% è la media di due mondi opposti. Con outlier la regola rifiuta **tutte** le 3200 pose, anche le 382 buone.

```
t3.py
all          n=6400 bad=2937 caught=1.000 good rejected=0.287
no outliers  n=3200 bad=119  caught=0.992 good rejected=0.199
outliers     n=3200 bad=2818 caught=1.000 good rejected=1.000
no out sigma 4  n=800 bad=110  caught=0.991 good rejected=0.713
```
Senza outlier, inoltre, i 119 casi cattivi sono tutti a 2 px (9) e 4 px (110), e a 4 px si rifiuta il 71% delle pose buone.
Nel gruppo con outlier la covarianza minima è 4.9° (`t16.py`): la soglia 2.5° non può accettarne nessuna. Alzare la soglia non basta:
a 8° prende il 91% e rifiuta il 67% delle buone, a 12° prende il 62% e ne rifiuta il 28%.
*Rimedio:* mostrare la tabella per gruppi e per rumore, non solo il totale; non scrivere che il criterio è scelto senza questa riserva.

### 2. A7: l'AUC 0.965 misura soprattutto "ci sono outlier?" e LS è il metodo sbagliato per quel test. SERIO. Riprodotto
`a7.py:15-16,37,64,151`.

Il 96% delle pose "cattive" (2818 su 2937) sono casi con outlier, e gli outlier (20-80 px) sono enormi rispetto al rumore.
```
t3.py (output tradotto)
AUC di covariance per riconoscere la SOLA presenza di outlier: 0.998
AUC di noise (scala dei residui) per lo stesso scopo:          1.000
Punteggio banale "ci sono outlier sì/no", AUC per "posa cattiva": 0.925
```
Un rilevatore che sa solo se ci sono outlier arriva a 0.925: il valore 0.965 aggiunge poco. Dentro ogni gruppo la covarianza ha 0.956 (senza outlier,
con rumori diversi mescolati), 0.842 (4 px) e 0.731 (con outlier). Lo 0.731 è detto onestamente, ma la frase principale è quella aggregata.

C'è poi un difetto di disegno: A5 mostra che LS con il 20% di outlier è inutile e poi A7 misura l'affidabilità **proprio di LS**.
Ho ripetuto un esperimento analogo con Huber e la covarianza pesata (`t4.py`, 4 yaw, seme diverso):
```
20% out  LS:    pose cattive 89%, AUC 0.783 | Huber: pose cattive 11%, AUC 0.949
         pose buone rifiutate a 2.5 gradi: LS 1.00   Huber 0.27
```
La conclusione quindi dipende dal solutore: con Huber il criterio funziona anche con outlier.
*Rimedio:* rifare A7 con il solutore robusto di A5 (o con entrambi) e dichiarare i gruppi separati.
Sull'altra metà: che kappa da solo sia "quasi caso" (0.55) è in parte lo stesso effetto di mescolanza: nei casi senza outlier è 0.76 e a rumore fisso 0.78-0.93.
Il report lo dice, ma il titolo "near chance" è facile da fraintendere.

### 3. A7: la previsione sulla potenza inversa è "confutata" da una scelta arbitraria. MEDIO. Riprodotto
`a7.py:35` (traslazione `0, 0, z`), claim `a7.py:163`; `DIARY.md` punto 5 di A7.

In A7 la testa sta **esattamente sull'asse ottico** (t_x = t_y = 0), a differenza di A1-A5. Lì i due autovalori più piccoli sono quasi uguali e il metodo rallenta.
```
(t14.py: rumore 1 px, J nella posa vera)
t14.py   t = (0,0,z):        mediana 46 iterazioni, 6% sotto 20,  lambda1/lambda2 = 0.88
         t fuori asse (come A2-A5): mediana 15 iterazioni, 69% sotto 20, lambda1/lambda2 = 0.54
t15.py   stesse pose campionate come in A2: fuori asse 14, spostate sull'asse 55.5
```
Con la distribuzione di pose usata altrove la previsione "sotto 20 nella maggior parte dei casi" sarebbe **confermata**.
*Rimedio:* usare la stessa posizione di `sample_pose`, oppure spiegare il rapporto lambda1/lambda2 (il costo atteso è log(tol)/(2 log(lambda1/lambda2)), in `t13.py` la correlazione con le iterazioni misurate è 0.98).
Nota: 1e-8 è la tolleranza sul cambio, non l'errore: in A7 l'errore vero supera 1e-8 nell'83% dei casi (mediana 2.3e-8), e lo 0.2% arriva al massimo di 500 iterazioni senza avviso (`reliability.py:30`).

### 4. A5: il consiglio finale non segue dai dati. MEDIO. Riprodotto
`a5.py:110`: claim con `True` fisso (quindi mai controllato): "Huber for moderate occlusions; Tukey refined from Huber is worth trying".

- La tabella dell'autore dice che **Tukey è uguale o migliore di Huber in mediana dal 5% in su** (partenza vicina), quasi sempre con meno iterazioni.
  Esempi (partenza vicina): raggruppati 20%: 0.72° contro 1.45°, sopra 5°: 0% contro 6%; sparsi 40%: 0.85° contro 1.96°.
  Con partenza DLT, sparsi, Huber ha poche code in meno (1-2% contro 1-3%), ma a 20% raggruppati perde (9% contro 3%).
- "Tukey da Huber vale la pena" l'ho provato (`t8.py`, stesse 150 prove):
```
colonne: LS Huber Tukey Tukey<-Huber RANSAC oracolo Tukey<-verità | >5°: Huber Tukey T<-H
raggruppati 30%: 15.36 14.02 1.39 8.61 0.80 0.77 0.74 | 0.75 0.42 0.54
raggruppati 40%: 17.83 20.34 17.38 20.32 0.98 0.94 0.94 | 0.96 0.78 0.95
```
  È **peggio** di Tukey da solo: Huber porta Tukey nel minimo sbagliato.
- "No IRLS method handles 40% clustered outliers" è vero solo per le partenze provate: partendo dalla verità, Tukey arriva a 0.94° (oracolo 0.94°). Il limite è la **partenza**, non la funzione di perdita. Non fa parte del verdetto.
- La mediana 1.4° di Tukey a 30% nasconde un 42% di errori sopra 5° (il dato è nella tabella).

*Rimedio:* correggere il consiglio (Tukey, o RANSAC, oppure Tukey con ripartenze) e dire che RANSAC usa la soglia 4 px **che conosce il rumore vero 1 px**.
A 3 px la stessa soglia gli costa: senza outlier 3.12° contro 1.80° di LS.

### 5. A5: costanti 1D applicate a norme 2D, e la conclusione ne dipende. MINORE. Riprodotto
`robust.py:22,24`. 1.345 e 4.685 danno efficienza 95% per residui scalari; qui si applicano alla norma di un vettore 2D.
Con rumore gaussiano pulito il 40% dei punti viene declassato, contro il 18% del caso 1D (`t13.py`).
L'effetto pratico è piccolo (Huber perde 1.4%), ma Tukey a 30% raggruppati passa da 42% di fallimenti (4.685) a 15% con (1.0, 3.5) e 67% con (2.0, 6.0) (`t8.py`).
*Rimedio:* scrivere che la soglia è una scelta, e magari mostrare la variazione.

### 6. A4: FR è svantaggiato da una scelta d'implementazione. MEDIO. Riprodotto
`solvers.py:208-210,231`; claim `a4.py` ("while GN falls to 19% and FR to 36%"); grafico `basin`.

FR riparte solo se la direzione è quasi non di discesa. Il rimedio classico è ripartire ogni n passi (n = 6 incognite).
```
t5.py, da 150 gradi, rumore 1 px (stesso budget):
fr            successo 0.36  iterazioni 480
fr riparte ogni 6   successo 1.00  iterazioni 66
fr riparte ogni 12  successo 1.00  iterazioni 62
pr            successo 1.00  iterazioni 69
da 15 gradi: fr 45 iterazioni, con riavvio 31 (meno di PR, 37)
```
Quindi "FR crolla al 36%" è una proprietà di **questo FR senza riavvio** e non del metodo FR; con riavvio pareggia PR e il confronto FR contro PR cambia segno a 15°.
*Rimedio:* aggiungere FR con riavvio, o scrivere "FR senza riavvio periodico".

### 7. A4: costo dei metodi del primo ordine gonfiato dalla ricerca in linea. MINORE. Riprodotto
`solvers.py:165` calcola il gradiente a ogni prova anche quando Armijo fallisce, e c2 = 0.1 vale per tutti, anche per la discesa del gradiente.
```
t7.py (15 gradi, totale valutazioni F + J, mediana)
                  gd    fr    pr
c2=0.1 (codice)   920   242   214
c2=0.1, gradiente solo se serve   917   218   190
c2=0.4            584   257   167
c2=0.9            412   448   202
```
Il fattore 18 scende a circa 14 per il migliore (PR); la discesa del gradiente è gonfiata di oltre 2 volte.
Il claim "almeno 10 volte" e la classifica restano. *Rimedio:* scrivere "circa 14-18 a seconda della ricerca in linea".
L'ADAM invece ha avuto una taratura dedicata (7 passi): gli altri no, ma la ricerca in linea ne fa a meno.

### 8. A4: "LM è affidabile" vale per traslazione entro il 10%. MEDIO. Riprodotto
`solvers.py:266` (`perturb`), claim `a4.py`: "LM is the choice ... reliable when it is not".
Le partenze hanno la traslazione quasi giusta. Se la traslazione è sbagliata fino al 50% (`t5.py`, 150 gradi, 100 prove):
```
LM 0.90   PR 0.99   GN 0.19   (con 0.1: LM 0.99, PR 1.00)
```
I fallimenti di LM non sono stalli in un minimo locale: la testa scappa a distanza enorme (z da 700 a 14000 cm con verità 40-97 cm) e LM arriva al limite di 1000 iterazioni.
PR è più robusto di LM, nel report non compare.
*Rimedio:* aggiungere la prova con traslazione più sbagliata, e nominare PR come più sicuro ma 18 volte più caro.
Positivo: "LM e GN bene da vicino" regge.

### 9. A6: il vantaggio di tempo del warm start viene dalla nostra SVD in Python. MEDIO. Riprodotto
`a6.py:119-121`; `DIARY.md`, A6 punto 2 (la causa è ammessa nel diario, il verdetto dice solo "because our DLT costs more").
Con la stessa DLT ma la SVD di LAPACK (`t12.py`, `t9.py`):
```
                20 gr/s      200        600      (ms per frame)
DLT (nostra)    2.89        2.98       2.97
DLT (LAPACK)    0.579       0.580      0.592
warm            0.427       0.465      0.549
costo DLT sola: 2.47 ms nostra, 0.09 ms con LAPACK
```
Il fattore 6.5 diventa 1.36 a 20 gr/s e 1.08 a 600. La frase "it wins anyway on time" è quindi quasi tutta dovuta all'implementazione.
*Rimedio:* aggiungere il confronto con LAPACK e limitare la conclusione.
Anche i tempi di A3 (19/53/554 µs) sono della nostra SVD Jacobi; con LAPACK 8/13/10 µs a 60 righe (`t9.py`): l'ordine Cholesky < QR resta, il prezzo della SVD scompare.

### 10. A6: "il frontale fisso non fallisce mai" è scelto in modo favorevole. MINORE. Riprodotto
`a6.py:17` e `motion.py:17-18`: la partenza fissa è a 60 cm e la vera distanza è 60 ± 5 cm, testa vicino all'asse, yaw ± 40.
Con altre distanze resta senza fallimenti in quasi tutti i casi (buon segno) ma con 6 punti, testa a 40 cm, spostata di 8 cm, yaw fino a 85° fallisce il 2.7% e prende 19 iterazioni (`t9.py`).
Inoltre: solo 20 moti, nessun outlier; "never fails" dopo la lacuna ha 60 eventi per cella: il limite superiore al 95% è circa 5% per cella (regola del tre; sospettato, solo ragionamento).
La curva dopo la lacuna non cresce in modo regolare (6.95 a 200, 5.68 a 400): a 400 gr/s il periodo del moto (0.63 s) è quasi la durata della lacuna (9 x 0.064 = 0.57 s), quindi la testa è tornata vicino (ragionamento, non riprodotto).

### 11. A2: "con 30 punti nessun guadagno" vale per la rotazione, non per la traslazione. MINORE. Riprodotto
`a2.py:125-127`. In `results/A2/summary.csv` (30 punti, 4 px) l'errore di traslazione mediano è 0.244 (pixel) e 0.125 (Hartley), la metà. A 2 px 0.074 e 0.062; a 1 px 0.0336 e 0.0301.
*Rimedio:* dire "nessun guadagno sulla **rotazione**", e citare la traslazione.
"Nearly free" (`a2.py:136`) non è controllato dal codice: l'ho misurato io ed è vero (2.47 contro 2.34 ms, `t9.py`).

### 12. A7: covarianza leggermente gonfia alle grandi rotazioni. MINORE. Riprodotto
`reliability.py:42-43`: traccia di Cov(omega), dove omega è il vettore di Rodrigues. L'angolo fisico è Jr(omega) d_omega, che a 90° è più corto in due direzioni su tre.
```
t2.py (600 prove, solutore SciPy)  RMS errore angolare / previsto
yaw 0: 0.987    yaw 20: 0.96    yaw 60: 0.935    yaw 90: 0.90
```
Entro il 10%. La matrice 6x6 di Cov(theta) è corretta (rapporti 0.93-1.00). *Rimedio:* moltiplicare per lo Jacobiano destro, o dire che è un limite.

### 13. A7: raw contro scaled kappa, e "occhio", poggiano su pochi casi. MINORE. Riprodotto
`a7.py:156`: a 2 px ci sono solo 9 pose cattive. L'intervallo bootstrap al 95% della differenza raw - scaled è [0.001, 0.081], a 4 px scaled - raw è [-0.039, 0.077] (include lo zero). Il report lo ammette ("not clear", "only 9") ma la claim è verificata come "raw > scaled a 2 px e scaled > raw a 4 px", cioè come se fosse un fatto.
Altro: `a7.py:40` calcola la larghezza dell'occhio dalla posa **vera**, con rumore proprio e **senza outlier**, non dai landmark osservati.
Vicino al caso per la larghezza dell'occhio "confirmed ... 0.53" (diario, punto 3) nasconde 0.64 senza outlier, fuori dall'intervallo previsto 0.5-0.6.

### 14. A3: "QR 34 volte più preciso" dipende da una sola scelta di residuo. MINORE. Riprodotto
`a3.py:57,153`: ||r|| = ||J d|| fisso. Ho variato il rapporto (`t9.py`, kappa 1e6):
```
rapporto 1e-6: Cholesky/QR 5e6   0.1: 199   1: 24   10: 2
```
Vicino alla soluzione con rumore, il passo tende a zero e il rapporto residuo/passo è grande: lì Cholesky e QR si avvicinano (fattore 2).
"QR is worth its price near degeneracy" (claim 7) è quindi vero soprattutto per residui piccoli. *Rimedio:* aggiungere una riga con il rapporto.
La frase "Cholesky loses twice the digits" è controllata solo con `E > 1e4 E` (`a3.py:165`); ho letto la tabella e l'affermazione è giusta (pendenza di Cholesky circa 2 contro 1 di QR/SVD).

### 15. A4: il confronto tra criteri d'arresto a tolleranza 1e-6 è in parte arbitrario. MINORE. Riprodotto
`a4.py:21` (`CRITERIA`). Le tre grandezze hanno unità diverse. `t6.py`, discesa del gradiente, errore mediano con relativa di F:
```
tol 1e-6: 4.1e-03 gradi   1e-9: 1.2e-04   1e-12: 4.0e-06   (criterio gradiente a 1e-6: 5.9e-07)
```
La direzione della conclusione regge (si ferma sempre prima). Il numero "4e-3 contro 6e-7" è solo della tolleranza scelta. Per GN la relativa di F a 1e-9/1e-12 va bene quanto il gradiente: "worst choice" vale solo per i metodi lenti, come dice il testo.

### 16. Test: molti errori gravi non vengono visti. MEDIO. Riprodotto
Ho introdotto 45 errori, uno alla volta, nella copia e lanciato `pytest` (`mut.py`, l'elenco completo è nel suo output). Solo 9 sono stati visti, 36 no (di questi almeno 3 sono equivalenti o non esercitati: skew di K due volte, limite superiore di Gershgorin).
I più importanti che **passano**:
```
SURVIVED step_qr e step_svd sostituiti con Cholesky        (A3 perde tutto il senso)
SURVIVED Householder senza la scelta del segno
SURVIVED CG-FR e CG-PR sostituiti da discesa del gradiente
SURVIVED LM che accetta ogni passo (= GN), LM senza scaling, LM con damping 0.9
SURVIVED DLT con Hartley ignorato / varianti scambiate / kappa con sigma12
SURVIVED pesi senza radice nel LS pesato
SURVIVED kappa_scaled = kappa grezzo; sigma_min = sigma_max; Gershgorin con raggio doppio
SURVIVED Adam senza correzione del bias; scaled ignorato; perturb senza traslazione
SURVIVED in a6: failed sempre False; in a7: segno di eye; in a4: tolleranza delle regole x 1e6
```
Tra i sopravvissuti ci sono anche mutazioni discutibili, per esempio `max_pass=3` al posto di 100.
Attenzione: una parte di questi sarebbe presa dalle "claim" negli esperimenti (per esempio la pendenza di A3, o PR contro FR in A4), non dai test. Non ho verificato quali mutazioni le claim intercetterebbero.
*Rimedio:* test con soluzioni note (matrici malcondizionate con QR/SVD molto più precisi di Cholesky, confronto passo per passo di FR/PR/ADAM con una formula a mano, IRLS contro la minimizzazione diretta come in `t1.py`, test su cosa fa Hartley).
Nessun test esercita gli esperimenti (`nmproj/experiments/`).

### 17. Integrità: cosa si può e non si può provare. MINORE
- Non ci sono commit per A1-A7 (`git status` mostra tutto non tracciato): "previsto prima" non è dimostrabile. `report.py:10` ha `predicted_in_advance=True` **di default**: è una dichiarazione, non una prova. A2 la imposta onestamente a False. La frase "a choice made before looking at the curve" (soglia 2.5°, `a7.py:132`) non è provabile.
- Il diario ammette che le soglie delle claim sono state messe **dopo** aver visto i dati (nota di A3), quindi "verdict: all claims hold" non è un test delle previsioni. Vale anche per A4-A7, dove non è ripetuto (sospetto, dal codice delle claim).
- Alcune claim hanno `True` fisso (`a5.py:110`, `a7.py:166`); il diario lo dice per due raccomandazioni.
- Piccole differenze tra diario e file: LM ordine 1.14 (diario) e 1.14/1.15 (tabelle diverse del report); A6 "0.46 contro 2.94 ms" (diario) e 0.44/2.87 (report): diversa esecuzione.
- Nel resto, le previsioni e gli esiti del diario coincidono con i file, comprese quelle confutate, che sono raccontate senza nasconderle (A2, A3 punto 7, A4 punti 5 e 6, A6 punto 4, A7 punti 2 e 5).

### Nota piccola (sospettato)
- `reliability.py:30`: `inverse_power` restituisce il valore senza dire che non ha raggiunto la tolleranza.
- A1 a A5 usano tutti i punti anche a yaw 90°, dove metà volto non si vede (dichiarato in A1 e A4 "Limit"). I landmark con outlier "raggruppati" possono cadere su zone non visibili.

---

## Giudizio per passo

| Passo | Giudizio | Perché |
|---|---|---|
| A1 | **affidabile** | Jacobiano e proiezione verificati con SciPy (1.6e-10) e OpenCV; pendenze 1.000 e 2.000 rifatte; CSV identico |
| A2 | **affidabile con riserve** | Dati e SVD giusti; la frase sul rumore dimentica la traslazione (punto 11); spiegazioni come "insensitive to column scaling" l'ho confermata, la causa a 6 punti è dichiarata non provata |
| A3 | **affidabile con riserve** | Pendenze e riferimento esatto corretti; il "34x" e il "vale il prezzo" dipendono dal residuo, i tempi dalla nostra SVD (punti 14, 9) |
| A4 | **affidabile con riserve** | GN, LM, ADAM, ordine e rapporto di convergenza verificati; FR svantaggiato, costi primo ordine gonfiati, "LM affidabile" troppo generale (6, 7, 8, 15) |
| A5 | **affidabile con riserve** | Huber e Tukey coincidono con SciPy; il consiglio finale è sbagliato e le costanti sono arbitrarie (4, 5) |
| A6 | **affidabile con riserve** | Iterazioni giuste e ripetibili; la conclusione sul tempo è un artefatto dell'implementazione, partenza fissa favorita (9, 10) |
| A7 | **non affidabile** (nella conclusione) | I singoli numeri e l'AUC sono giusti, ma la conclusione poggia su una mescolanza e su LS con outlier; soglia inservibile con outlier; "potenza inversa confutata" è un artefatto (1, 2, 3) |

---

## Cosa ho verificato e trovato corretto

| Cosa | Metodo | Esito |
|---|---|---|
| Esecuzione completa e test | `pytest` (98 passati); `python -m nmproj run` A1-A7 in copia | Tutti i CSV identici tranne i tempi; tutte le claim reggono; A4 conclude |
| Jacobiano | `scipy.optimize.approx_derivative` con proiezione mia, 200 pose | errore relativo massimo 1.6e-10 |
| LM e GN | `scipy.optimize.least_squares`, 200 problemi, 2 px, partenza 20° | differenza massima 8e-7°, costo uguale a 1e-14 |
| IRLS Huber e Tukey | BFGS di SciPy sulla loss per landmark con la stessa scala, 4 frazioni | differenza mediana 1e-5°, scala a punto fisso (1e-5), convergenza 100% |
| Rapporto asintotico di GN | raggio spettrale di I - (JᵀJ)^-1 H, calcolato da me | teoria 0.0053 (1 px), 0.0207 (4 px), 0.0873 (outlier) contro 0.0089, 0.0186, 0.0882 misurati; il primo è un po' alto perché la media include i primi passi (gli ultimi 5) |
| Covarianza | 600 simulazioni con SciPy, 5 pose, 2 rumori | matrice corretta (0.93-1.00); angolo a 90° sovrastimato del 10% (punto 12) |
| AUC | `sklearn.roc_auc_score` su 6 punteggi | identica a 1e-15 |
| SVD Jacobi | vettore nullo noto con colonne riscalate 1e0, 1e3, 1e6 | errore Jacobi 8e-16 / 8e-16 / 1e-15, LAPACK 4e-16 / 7e-15 / 3e-13: "insensibile allo scaling" è vero |
| DLT e normalizzazione, K rimosso | lettura delle formule, confronto LAPACK (t11) e pixel-Hartley uguale a calibrata-Hartley (coerente: pixel quadrati) | corretto; `sigma_1/sigma_11` è una scelta sensata |
| Ordine di GN e LM | rilancio; derivato: per LM e_{k+1}/e_k cala come 3^-k | il 1.14 di LM è coerente con la spiegazione (ordine 1, superlineare) e il 2.04 con damping 0.01 è misurato |
| LM (predetto, rapporto di guadagno, aggiornamento di Nielsen) | derivazione a mano | corretto; `predicted = 1/2 h·(λD²h − g)` giusto |
| Huber, Tukey, MAD; formule CG e ADAM; Gershgorin; potenza inversa | derivazione a mano | corrette (il limite inferiore di Gershgorin negativo non è un errore) |
| RANSAC contro IRLS con outlier raggruppati | `t8.py`, 3 rumori, 30 e 100 punti | la conclusione "IRLS fallisce da 30-40% raggruppati, RANSAC no" regge; a 3 px RANSAC è meno netto |

Cholesky contro QR (pendenze 2 e 1) e il punto di rottura vicino a 1e9 non li ho rifatti da zero, ma i CSV si ripetono identici e il confronto con la mia prova sul residuo è coerente.

---

## Cosa non ho potuto verificare

- L'ordine degli eventi (previsioni prima dei dati): nessun commit; le date dei file sono di una sola giornata e la copia le ha in parte azzerate.
- A8 e dati reali: mancano le registrazioni. Le affermazioni su Sigillum (97 sessioni, 22.3% di teste mancanti, 16 fps, soglia 0.01, dt 0.048-0.079) non sono controllabili.
- La pagina web (`app/`): solo test API passati e lettura veloce di alcuni testi; non l'ho aperta.
- Il modello del volto e la lista di landmark "rigidi" (solo plausibilità): nessuna prova che i punti scelti siano davvero rigidi.
- I tempi assoluti (dipendono dalla macchina) e `A4_tune` oltre alla riproduzione.
- Quali mutazioni dei test verrebbero prese dalle claim degli esperimenti.

---

## Cinque domande che il professore farebbe

1. **"La vostra soglia di 2.5° in A7: con outlier quante pose buone butta via?"** (Tutte. Perché avete misurato con LS se A5 dice che LS non resiste? E l'AUC 0.965 quanto vale rispetto a "ci sono outlier?", che fa già 0.925?)
2. **"FR fallisce nel 64% dei casi a 150°: è il metodo o la vostra implementazione?"** (Con riavvio ogni 6 passi il successo è 100%.)
3. **"In A6 il warm start è più veloce perché è meglio o perché la vostra SVD è lenta?"** (Con LAPACK il vantaggio è 1.4 volte a bassa velocità e 1.1 ad alta.)
4. **"Perché 1.345 con residui bidimensionali, e perché consigliate Huber se Tukey vince in tabella?"** (Non c'è buon motivo; e "Tukey da Huber" è peggio, dato che Huber porta nel minimo sbagliato.)
5. **"Se scambio QR con Cholesky, quale test se ne accorge?"** (Nessuno. E quale parte delle previsioni si può dimostrare scritta prima?)
