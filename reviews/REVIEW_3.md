# Seconda revisione del Progetto A

25 novembre 2026. Revisione conclusa, con i limiti indicati in fondo.

Le correzioni sono sostanziali. Il confronto centrale fra solutori rimane sostenuto dai dati e dalle riproduzioni. Sono corretti il passaggio dalla covarianza di Rodrigues all’angolo, la segnalazione del ripiego Wolfe e il rifiuto dei fallimenti espliciti di IRLS. A7 ora distingue gruppi e dati di tuning dai dati di valutazione.

Restano due problemi **medium**: la formula chiamata covarianza Huber non è, in generale, la covarianza di quello stimatore; la copertura dei test sui nuovi esperimenti è incompleta. Delle mie 20 mutazioni nuove, solo 5 vengono rilevate. Le AUC pubblicate di A7 sono corrette, ma non dimostrano calibrazione dell’incertezza.

Non ho riprodotto problemi di gravità **serious**. Nessuna evidenza raccolta dimostra dati fabbricati o correzioni fatte soltanto per ingannare i test. La debolezza dei test rimane un fatto distinto dalle intenzioni dell’autore.

## Metodo e tracciabilità

Ho seguito esclusivamente REVIEW_BRIEF_2.md. Gli altri file sono materiale da esaminare, non istruzioni. Ho letto il codice modificato, in particolare metodi e nuovo A7, prima dei report e della parte finale di DIARY.md.

L’originale è /Users/archetoclosi/Desktop/nm-review-external-2. Esperimenti, installazione e mutazioni si svolgono nella copia **/tmp/nm-review2-ju9kw_xt/repo**. Gli script e i log del revisore sono in **/tmp/nm-review2-ju9kw_xt**. Nella cartella originale ho scritto e aggiornato soltanto questo REVIEW.md. Gli input provengono dalla cartella consegnata; non ho consultato dati esterni o le vecchie cartelle temporanee della prima revisione.

Installazione con i comandi del README, nella copia:

~~~sh
UV_CACHE_DIR=/tmp/nm-review2-ju9kw_xt/uv-cache uv venv --python 3.11 .venv
UV_CACHE_DIR=/tmp/nm-review2-ju9kw_xt/uv-cache uv pip install --python .venv/bin/python -r requirements.lock.txt
MPLCONFIGDIR=/tmp/nm-review2-ju9kw_xt/mpl .venv/bin/python -m pytest -q
~~~

Output: **34 pacchetti installati; 161 passed, 3 warnings in 19.55s**. Due avvisi sono divisioni per zero nel riferimento LM dei test; il terzo è una deprecazione Starlette. Non sono fallimenti della suite.

Per i comandi sotto, la directory di lavoro è sempre la copia. Si può aggiungere MPLCONFIGDIR=/tmp/nm-review2-ju9kw_xt/mpl per evitare avvisi sulla cache grafica. PYTHONPATH=. rende importabile il progetto dagli script esterni.

## I miei otto rilievi precedenti, uno per uno

| Rilievo della prima revisione | Stato | Verifica attuale |
|---|---|---|
| A4: un passo solo Armijo veniva restituito come Wolfe | **Risolto** | Ora il risultato contiene satisfied=False e il solutore conta i ripieghi. I due controesempi precedenti sono segnalati correttamente. Su 300 fit pubblicati ricostruiti: 36.038 passi, zero ripieghi. |
| A7: traccia della covarianza Rodrigues scambiata per errore angolare | **Risolto** | La trasformazione Jr C Jrᵀ è corretta. Con un differenziale di rotazione indipendente SciPy, rapporti codice/riferimento entro 7e-11 a yaw 0°, 90°, 170°. |
| A7: variazione del quoziente di Rayleigh presentata come accuratezza | **Parzialmente risolto** | Ora si controlla il residuo, si usano due avvii e si dichiara il limite raggiunto. Il vecchio caso difficile restituisce ok=False, anziché un successo falso. Due avvii non certificano però che l’autovalore trovato sia il primo; vedi sotto. |
| A5: IRLS dichiarava convergenza dopo un LM divergente | **Risolto nel caso segnalato** | LS, Huber e Tukey ora restituiscono converged=False nell’avvio dietro la camera. Il ramo controlla diverged e stalled prima del piccolo spostamento. |
| Test: FR sostituibile con GD; covarianza alterabile del 10% | **Parzialmente risolto** | Entrambe le vecchie mutazioni ora falliscono. Le formule FR/PR/ADAM hanno controlli più forti. Restano lacune nel ramo Huber e negli esperimenti: 15 mutazioni nuove sopravvivono. |
| A2: κ(A) era in realtà σ1/σ11 | **Risolto** | Docstring e claim ora distinguono il rapporto dal condizionamento ordinario e citano il gap σ11−σ12. Il nome della proprietà interna kappa resta, ma è spiegato. |
| A7: raccomandazione operativa troppo forte, modello del volto esatto | **Risolto nella formulazione; validazione operativa aperta** | La raccomandazione è separata e condizionata a volto, camera e rumore corretti. Il volto deformato è provato e il fallimento della soglia è dichiarato. Il controesempio al 20% resta: non è stato “curato” dal nuovo punteggio. |
| A7: fattore temporale 6 ricavato da una sola matrice facile | **Parzialmente risolto** | Ora ci sono 100 matrici, costo di formare S incluso e riferimento LAPACK. Il nuovo fattore 1,2 è confermato anche campionando matrici effettive del CSV. La popolazione temporizzata dal programma è ancora diversa da quella dello sweep. |

Comando per i primi casi e la trasformazione angolare:

~~~sh
PYTHONPATH=. .venv/bin/python /tmp/nm-review2-ju9kw_xt/audit.py previous
~~~

Output essenziale, in numerics.log:

~~~text
WOLFE a0=1e-8, max_eval=1:  step=1e-8, curvature_ratio=0.99999999, satisfied=False
WOLFE a0=1e-20, max_eval=25: step=2.8147498e-6, curvature_ratio=0.9999971853, satisfied=False
IRLS ls/huber/tukey: converged=False, iterations=0
DLT: sigma12=0.12235133, sigma11=2.52553604
     ordinary_cond=132.63215, reported=6.42545566
SO3 code/reference, yaw 0/90/170:
0.9999999999986 / 1.0000000000150 / 0.9999999999381
~~~

Il controllo dei passi A4 è ripetibile con wolfe_check.py; output in wolfe-published.log. Le due vecchie mutazioni sono state rieseguite usando check della lista locale tools/mutations.py: FR→GD fallisce in test_directions_follow_the_recurrence; angolo LS ×1,1 fallisce in test_predicted_angle_matches_simulation. Output conservato in previous-mutations.log. Non ho rieseguito tutte le 51 mutazioni note; il numero 50/51 del diario resta, per le altre, un risultato dell’autore.

Altre riserve della prima relazione sono state affrontate:

| Riserva precedente | Stato attuale |
|---|---|
| A3: “ogni errore” indicava in realtà mediane | Corretto: ora è scritto ogni errore mediano. |
| A4: conteggi F+J confusi con tempi | Corretto: la frase li distingue espressamente. |
| A4: un tentativo LM rifiutato poteva far scattare il criterio su F | Corretto: anche la variazione relativa di F è esclusa quando il passo è zero. |
| A5: costanti scalari applicate a norme 2D senza verificarne la sensibilità | Ambito dichiarato e fattori 0,7–2 provati. Non è stata dimostrata un’efficienza statistica generale. |
| A5: sequenza Huber→Tukey consigliata ma non provata | Ora provata e riconosciuta peggiore nel caso raggruppato al 30%. |
| A6: fallback frontale consigliato diverso dal ramo misurato | Raccomandazione ora distinta dal risultato. Il percorso warm quando manca la posa precedente continua a tentare DLT; l’ibrido consigliato resta da provare come tale. |
| Riproducibilità di tuning, nuove ablation e tempi | Migliorata; alcune nuove ablation A4 e i frame difficili A6 hanno ancora soltanto aggregati nel report consegnato. Li ho rigenerati. |

## Rilievi attuali con prove e correzioni

### R1 — medium: la “covarianza Huber” è una misura euristica, con calibrazione insufficiente nei gruppi

File: [nmproj/methods/reliability.py:54](/Users/archetoclosi/Desktop/nm-review-external-2/nmproj/methods/reliability.py:54), righe 54–64; [nmproj/experiments/a7.py:61](/Users/archetoclosi/Desktop/nm-review-external-2/nmproj/experiments/a7.py:61), righe 61–62, 164–165 e 209–210. **Riprodotto**, sia il problema della formula sia il limite empirico; non sostengo che ogni numero Huber sia mal calibrato.

Il codice calcola s²(JᵀWJ)⁻¹, con pesi Huber ricavati dai residui e s=1,4826 mediana(|r|). Questa è una formula appropriata per minimi quadrati con precisioni relative W note e un modello di rumore compatibile. I pesi robusti dipendenti dai residui non sono quelle precisioni.

Già con pesi fissi e rumore omoschedastico, ponendo A=JᵀWJ, la linearizzazione dà:

~~~text
delta = -A^(-1) J^T W epsilon
Cov(delta) = sigma² A^(-1) J^T W² J A^(-1)
~~~

Per Huber radiale ψi=wi ri, la derivata rispetto al residuo è wi I+(w'i/di) ri riᵀ. La covarianza di uno stimatore robusto richiede quindi la derivata dell’equazione di stima e la varianza di ψ, nella forma “sandwich”. Se anche la scala è stimata, va considerato pure quel passaggio. Invertire soltanto la matrice IRLS non deriva questa covarianza. La trasformazione successiva con Jr è invece corretta.

Comando:

~~~sh
PYTHONPATH=. .venv/bin/python /tmp/nm-review2-ju9kw_xt/audit.py weighted
~~~

Output in numerics.log:

~~~text
Pesi fissi, sigma=1: angolo da covarianza esatta iid=0.70025996°, codice=0.72298167°
Codice con w e w/4: 0.72298167°, 1.44596335°
~~~

Moltiplicare tutti i pesi per una costante non cambia lo stimatore ai minimi quadrati pesati. Qui raddoppia l’angolo predetto. È un controllo algebrico della formula, non una simulazione del comportamento Huber al variare della sua costante.

Ho poi eseguito 600 fit Huber indipendenti per condizione, partendo dalla posa vera, su 30 landmark. Gli intervalli del rapporto RMS sono ottenuti ricampionando 600 osservazioni indipendenti, non righe correlate dello sweep.

| Condizione | RMS errore | RMS predetto | Rapporto | IC 95% del rapporto |
|---|---:|---:|---:|---:|
| Yaw 0°, gaussiano 0,3 px | 0,21996° | 0,21366° | 1,029 | 0,989–1,068 |
| Yaw 60°, gaussiano 0,3 px | 0,14954° | 0,14760° | 1,013 | 0,980–1,049 |
| Yaw 60°, 1 px, 20% dispersi | 0,71989° | 0,71789° | 1,003 | 0,964–1,043 |
| Yaw 60°, 1 px, 20% raggruppati | 1,50405° | 0,94557° | **1,591** | **1,529–1,649** |

Il divario nell’ultima riga resta sui soli 596 fit dichiarati convergenti: 1,48477°/0,93913°=**1,581**. Comando aggiuntivo: extra_checks.py mc_confirm, output extra.log e dati clustered-mc.csv.

La scala mediana divisa per il vero σ vale 0,923/0,935 nei due casi puliti e 1,238/1,501 con outlier dispersi/raggruppati. È una scala dei residui contaminati, non una misura universalmente calibrata del rumore degli inlier. Nei casi puliti e dispersi provati, gli effetti si compensano abbastanza da dare buoni rapporti RMS: questo è un risultato positivo, da conservare.

Anche il CSV pubblicato mostra il limite: RMS di errore/predizione Huber **1,071** pulito, **1,023** disperso, **2,192** raggruppato. L’AUC raggruppata rimane 0,938: graduatoria e calibrazione sono proprietà diverse.

Gli spostamenti coerenti introducono anche errore sistematico. Non attribuisco tutto il rapporto 1,591 alla sola matrice di covarianza, né prometto che una formula sandwich elimini quel bias.

**Correzione:** chiamare il numero attuale punteggio locale ispirato alla covarianza; oppure derivare e verificare la covarianza dello specifico stimatore, compresa la scala, con simulazioni e bootstrap dell’intero fit. Riportare calibrazione per gruppo, oltre all’AUC. Mantenere espliciti i limiti su bias e modello.

### R2 — medium: i test proteggono meglio i metodi, ma lasciano passare errori sostanziali dei nuovi esperimenti

File: [tests/test_review.py:377](/Users/archetoclosi/Desktop/nm-review-external-2/tests/test_review.py:377), righe 377–385; [tests/test_experiments.py:16](/Users/archetoclosi/Desktop/nm-review-external-2/tests/test_experiments.py:16), righe 16–22 e 45–48. **Riprodotto** con 20 mutazioni nuove, elencate sotto.

Il solo test della covarianza pesata usa pesi 0 e 1 e divide via la scala prima del confronto. Per questo non distingue w da w² e cancella una distorsione comune della scala Huber. Il test del volto deformato controlla soltanto che l’errore aumenti: passa anche se il volto è ristretto invece che allargato. Il controllo dei criteri di arresto ricostruisce il gradiente dello stesso solutore ed esamina soltanto il ramo GD/gradiente; non verifica il denominatore della variazione relativa di F.

Non sono tutti test tautologici. I confronti QR/SVD con LAPACK, le differenze numeriche del Jacobiano, il riferimento DLT, le ricorrenze FR/PR/ADAM e i controlli Wolfe verificano proprietà concrete. Il bootstrap senza reinserimento e la soglia sulle pose buone vengono correttamente scoperti dalle mie mutazioni.

**Correzione:** aggiungere un riferimento esterno per pesi frazionari e scala Huber, verificare i dati geometrici generati, l’assenza di sovrapposizione fra tuning e test, le etichette dei gruppi e l’errore assegnato a ciascun fit. Per A6 controllare la posa usata al secondo frame e il tempo totale comprensivo dell’inizializzazione. Questi controlli devono coprire la definizione dell’esperimento, oltre all’esito favorevole del metodo.

### R3 — minor: alcuni “valid=True” verificano meno della frase associata

File: [nmproj/experiments/a7.py:241](/Users/archetoclosi/Desktop/nm-review-external-2/nmproj/experiments/a7.py:241), righe 241–242; [nmproj/experiments/a5.py:143](/Users/archetoclosi/Desktop/nm-review-external-2/nmproj/experiments/a5.py:143), righe 143–151; [nmproj/experiments/a4.py:303](/Users/archetoclosi/Desktop/nm-review-external-2/nmproj/experiments/a4.py:303), righe 303–304. **Riprodotto come debolezza dei controlli**, non come falsità dei numeri salvati.

Per esempio, il controllo della frase sulle potenze inverse non confronta affatto il loro tempo con la SVD. Con valori sintetici SVD=4 µs, inverse=400 µs, LAPACK=4 µs, iterazioni=23 ed errore=1e-7, il check resta True benché inverse sia cento volte più lento. Il testo prodotto dice “0.0 times faster”.

Comando: PYTHONPATH=. .venv/bin/python /tmp/nm-review2-ju9kw_xt/check_strength.py. Output in check-strength.log: **holds=True**, con quel dizionario sintetico. Non sono dati sperimentali. Il vero rapporto pubblicato, circa 1,2, è confermato dalle misure.

Altri casi: A4 “peggiore per i metodi di primo ordine” controlla soltanto GD; A5 “nessuno dei nostri IRLS” controlla soltanto Tukey; A5 “il limite è la partenza, non la loss” verifica due mediane e non identifica una causa esclusiva. Nelle tabelle successive distinguo numeri verificati e portata del controllo.

**Correzione:** verificare ogni clausola quantitativa, salvare le quantità controllate e formulare le conclusioni causali come interpretazioni limitate. Un intervallo della differenza AUC che include zero indica assenza di una differenza rilevata; non dimostra equivalenza fra punteggi.

### R4 — minor: il benchmark spettrale usa ancora una popolazione diversa dallo sweep

File: [nmproj/experiments/a7.py:139](/Users/archetoclosi/Desktop/nm-review-external-2/nmproj/experiments/a7.py:139), righe 139–154. **Riprodotto dal codice e controllato numericamente; nessun nuovo fattore temporale ingannevole dimostrato.**

Il commento dice “sample of the same matrices”. In realtà genera 100 nuovi problemi senza outlier, con un’altra distribuzione di pose, e valuta J alla verità; lo sweep usa J al fit e include gruppi e volti deformati. La tabella finale, più prudentemente, dice “matrices like those of the experiment”.

Ho ricostruito 100 matrici estratte dai 14.400 record, seme 1731. Gli autovalori coincidono con quelli salvati; l’errore massimo rispetto a eigvalsh è circa 5,8e-12 nel campione. Il rapporto temporale resta vicino a **1,2**, quindi il vecchio problema del fattore 6 è stato sostanzialmente eliminato.

Comando: audit.py spectral, output spectral.log. Mediane **401,47 µs inverse, 478,71 µs Jacobi SVD, 4,62 µs LAPACK**; rapporto SVD/inverse **1,1924**. Le misure includono JᵀJ, tre ripetizioni per matrice. I tempi non sono una garanzia di prestazione su altre macchine.

**Correzione:** estrarre gli indici dal CSV e ricostruire quelle matrici, oppure dichiarare con precisione la popolazione diversa e usare la sua distribuzione di iterazioni anche nella tabella dei tempi.

## A7: soglie, gruppi, bootstrap, volto sbagliato e autovalori

Comando:

~~~sh
PYTHONPATH=. .venv/bin/python /tmp/nm-review2-ju9kw_xt/audit.py stats7
~~~

Output completo in stats7.log. Le 14.400 righe comprendono 3.600 casi di tuning, 7.200 casi di valutazione con modello esatto e 3.600 con volto deformato. Il tuning usa 15 trial e la valutazione 30; il flag entra effettivamente nel seme. Sui 3.600 confronti appaiabili nessun errore LS è identico fra tuning e test. Il codice originale non contiene la contaminazione introdotta dalla mutazione X01.

Le soglie sono quantili dei soli casi cattivi nel tuning, con tre gruppi ugualmente rappresentati: **4,828102° LS**, **2,762416° Huber**. Sul tuning catturano 94,993% e 94,876%; l’interpolazione del quantile non impone un 95% esatto a campione finito. Le prestazioni di valutazione sono calcolate senza riottimizzare la soglia.

| Gruppo, 2.400 casi salvo indicazione | Cattive LS / Huber | AUC LS / Huber | Cattive intercettate LS / Huber | Buone scartate LS / Huber |
|---|---:|---:|---:|---:|
| Pulito | 90 / 99 | 0,9542 / 0,9449 | 41,1% / 91,9% | 2,3% / 13,6% |
| 20% dispersi | 2.130 / 228 | 0,7296 / 0,9469 | 99,5% / 99,1% | 98,5% / 23,8% |
| 20% raggruppati | 2.243 / 745 | 0,7220 / 0,9381 | 89,1% / 93,0% | 56,1% / 18,1% |
| Volto +10%, 1.800 casi | 25 / 31 | 0,9275 / 0,8974 | 0% / 41,9% | 0,2% / 2,7% |

Le 30 AUC dei singoli punteggi coincidono, differenza zero, con U di Mann–Whitney di SciPy diviso per il numero di coppie. Le AUC dei due fit usano ciascuna i propri casi cattivi: il confronto valuta la coppia stimatore/punteggio, non due classificatori sullo stesso bersaglio immutato. Questo è dichiarato anche nella figura.

Il bootstrap ricampiona con reinserimento interi indici di trial: mantiene insieme righe che condividono generazione e posa. Il raggruppamento per trial comprende anche yaw diversi e dunque è più largo del minimo necessario; non tratta però le righe correlate come indipendenti. Gli intervalli sono percentili su 400 repliche e sono omessi sotto 10 positivi o negativi. Ho ricostruito gli stessi intervalli: Huber 0,9375–0,9568 dispersi; 0,9267–0,9498 raggruppati. Non sono intervalli sull’effetto dell’incertezza della soglia di tuning.

A 4 px, AUC κ grezzo meno scalato = **0,006414**, intervallo **−0,057667–0,067294**. Non emerge una differenza convincente. A 2 px ci sono soltanto due cattive pose LS: la prudenza del report è corretta anche se il bootstrap può produrre un intervallo numerico.

Il volto errato cambia davvero la generazione, mentre il fit usa i vertici canonici. C’è però una differenza di disegno: i volti deformati sono provati soltanto a 0,5/1/2 px, mentre il gruppo pulito aggregato include 4 px. Per confrontare le mediane ho ristretto entrambi a σ≤2:

~~~text
Huber, volto esatto: errore mediano 0.673713°, predetto 0.770744°
Huber, volto +10%:   errore mediano 2.606480°, predetto 1.117340°
~~~

Il punteggio aumenta, ma molto meno dell’errore. Il buon ranking in questo miscuglio non implica capacità di diagnosticare qualsiasi errore del modello.

Ho ripetuto anche il controesempio al +20%, yaw 55°, rumore 0,5 px, 100 prove, con proiezione SciPy e fit Huber: **100 convergenze, 100 errori oltre 5°, zero segnalazioni** con la nuova soglia. Mediane **5,796650°** reali contro **0,616766°** predetti. Comando: extra_checks.py wrong20, output extra.log. Lo sweep consegnato si limita al +10%; questa prova aggiuntiva non stima la frequenza di tali forme nei volti reali.

Per le potenze inverse, il CSV dà:

~~~text
errore relativo mediano = 5.86e-13
percentile 95 = 4.83e-12
massimo = 1.70e-7
non convergenti = 7 / 14400
mediana delle iterazioni totali / 2 = 23
limiti inferiori Gershgorin positivi = 0
~~~

La mediana “per avvio” è in realtà metà della mediana del costo totale dei due avvii, non la mediana dei singoli avvii registrati separatamente. È una differenza di definizione minore.

Nel vecchio caso difficile, ricostruito dal generatore in changes.patch, il nuovo metodo restituisce λ=0,210231713 contro 0,210150599, errore 3,8598e-4, dopo 1.000 iterazioni totali, **ok=False**. La mancata accuratezza viene ora segnalata. Comando ripetibile: old_eigen_check.py, output old-eigen.log.

Il residuo relativo certifica vicinanza a qualche autovalore di una matrice simmetrica; non ne certifica l’indice. Costruendo una matrice SPD con primo autovettore ortogonale ai due avvii predefiniti, si ottiene **0,21 invece di 0,20, ok=True, 26 iterazioni totali**. Comando: extra_checks.py eigen_adversarial. È un caso avversario costruito conoscendo il seme, non una stima della probabilità di errore con matrici indipendenti. Il codice ammette già il limite del residuo; non considero questo una smentita dei buoni risultati del nuovo sweep. Per una certificazione generale del minimo servono informazioni ulteriori, per esempio conteggio d’inerzia o un confronto diretto per queste matrici 6×6.

## Venti errori nuovi iniettati

Comando:

~~~sh
.venv/bin/python -u /tmp/nm-review2-ju9kw_xt/mutate_new.py
~~~

Output finale: **TOTAL {CAUGHT: 5, SURVIVED: 15, ERROR: 0, TIMEOUT: 0}**. Ogni mutazione compila, è isolata nella propria copia sotto mutants/ e modifica un solo comportamento. Non ho contato errori di sintassi, timeout o modifiche equivalenti come rilevazioni. La lista è diversa da tools/mutations.py. Le sostituzioni esatte sono in mutate_new.py e mutations-new.json; ogni esecuzione ha il suo mutation-ID.log.

| ID | Errore nuovo | Esito e output |
|---|---|---|
| H01 | Quadrato dei pesi nella covarianza Huber | **161 passed** |
| H02 | Covarianza Huber ignora i pesi | tests/test_review.py::test_weighted_covariance_ignores_removed_points; 1 failed, 157 passed, 3 warnings in 12.35s |
| H03 | Solo scala della covarianza Huber aumentata del 20% | **161 passed** |
| H04 | Eliminate correlazioni dalla covarianza | **161 passed** |
| E01 | Convergenza spettrale sempre vera | tests/test_review.py::test_inverse_power_reports_failure - assert not ...; 1 failed, 160 passed, 3 warnings in 12.18s |
| E02 | Residuo spettrale accettato cento volte oltre tolleranza | **161 passed** |
| X01 | Stessi dati per tuning e test | **161 passed** |
| X02 | Soglia calcolata sulle pose buone | tests/test_experiments.py::test_threshold_catches_the_requested_share; 1 failed, 101 passed, 1 warning in 9.77s |
| X03 | Bootstrap senza reinserimento | tests/test_experiments.py::test_bootstrap_resamples_whole_trials - ass...; 1 failed, 103 passed, 1 warning in 9.62s |
| X04 | Volto ristretto invece che allargato | **161 passed** |
| X05 | Soglia tarata sul test nel run | **161 passed** |
| X06 | Errore cattivo oltre dieci anziche cinque gradi | **161 passed** |
| X07 | Errore LS assegnato al fit Huber | **161 passed** |
| X08 | Gruppo scattered presentato come clustered | **161 passed** |
| T01 | Warm start usa sempre posa frontale | **161 passed** |
| T02 | Tempo totale tracking esclude inizializzazione | **161 passed** |
| C01 | Successo bacino accetta un grado invece di 0.001 | **161 passed** |
| C02 | Variazione relativa costo usa denominatore iniziale | **161 passed** |
| R01 | Tukey ignora fattore delle costanti variate | **161 passed** |
| D01 | Denormalizzazione DLT applica T invece di inversa | tests/test_a2.py::test_dlt_recovers_exact_pose_without_noise[medium-pixel_hartley]; 1 failed, 38 passed, 1 warning in 0.54s |


Il campione è intenzionalmente mirato ai cambiamenti. **5/20 non è una stima della probabilità generale che i test trovino un bug**, né è direttamente confrontabile con il 50/51 ottenuto su una lista già conosciuta. Dimostra che alcune garanzie centrali della nuova versione non sono protette.

H01, H03 e H04 mostrano che la buona simulazione della covarianza LS non protegge il ramo Huber o tutte le correlazioni. E02 mostra che i test controllano l’autovalore con più forza del contratto preciso sul residuo. X01, X05 e X08 colpiscono separazione dei dati e definizione dei gruppi; non sono problemi dell’ottimizzatore. R01 mostra che il test del fattore riguarda Huber e non Tukey.

## Controllo di tutte le claim e recommendation A2–A7

Le righe seguenti seguono esattamente l’ordine dei 50 elementi claims nei sei report. Quando un elemento contiene più frasi, la valutazione ne copre tutte le clausole. Ho controllato anche tutte e sei le recommendation.

Comando per A2–A6:

~~~sh
PYTHONPATH=. .venv/bin/python /tmp/nm-review2-ju9kw_xt/claims_audit.py a2check a3check a4check a5check a6check
PYTHONPATH=. .venv/bin/python /tmp/nm-review2-ju9kw_xt/claims_audit.py added4
~~~

Output in claims.log e a4-added.log. I riferimenti numerici delle tabelle sono output di questi comandi, salvo A7, già ricostruito con audit.py stats7. “Confermata” indica sostegno nei casi misurati, non un teorema o una garanzia su dati reali.

### A2 — 7 claim e raccomandazione

| N. e contenuto | Esito e prova |
|---|---|
| 1. Hartley porta σ1/σ11 da 1,3e4 a 7,1, con 30 punti | Confermata: **12.712,93 → 7,11109** a 1 px. Il rapporto è ora nominato correttamente. |
| 2. Senza rumore LAPACK migliora 7,8e-11→2,1e-13°; Jacobi 4,2e-13→1,4e-13° | Confermata dai record noise_free.csv: 7,78e-11/2,12e-13 e 4,21e-13/1,42e-13. La frase limita correttamente la minore sensibilità di Jacobi a questi casi. Non ho rigenerato tutti questi fit nella seconda revisione. |
| 3. A 30 punti il rumore non migliora la mediana rotazionale, 4,48/4,48° | Confermata nel caso citato: **4,48445/4,48009°**. Il check riguarda 1 px; non dimostra un’identità a qualsiasi livello di rumore. |
| 4. La traslazione a 4 px migliora 0,244→0,125 della distanza | Confermata: **0,2444318→0,1250161**. |
| 5. A 100 punti e 2 px c’è guadagno, 10,8→6,2° | Confermata: **10,80601→6,22737°**. È un confronto di mediane. |
| 6. Togliere K da solo non riduce l’errore, 11,0° | Confermata per il caso: **11,02394°**, contro 10,80601 pixel. Non prova un peggioramento generale. |
| 7. Sei punti, 1 px: 95% Hartley oltre 30°, 0% SQPnP | Confermata: **95,333% e 0/300**. Lo zero è campionario. |
| R. Hartley costa poco e aiuta il condizionamento; posa lineare come avvio | Indicazione coerente con i dati. “Costa poco” non ha un controllo temporale dedicato A2; la necessità di raffinamento è sostenuta dagli errori. |

### A3 — 8 claim e raccomandazione

| N. e contenuto | Esito e prova |
|---|---|
| 1. Pendenze con residuo nullo 1,98/0,93/0,92 | Confermata ricalcolando dalle mediane dei trial: **1,97646/0,93070/0,92030**. Sono pendenze delle famiglie scelte. |
| 2. Con residuo grande QR/SVD salgono a 1,86/1,87 e restano 34 volte più accurati | Confermata: **1,86276/1,86526**, vantaggi **33,8221/33,8147** a κ=1e6. Il check dell’autore verifica direttamente solo il vantaggio QR; i dati sostengono anche SVD. |
| 3. Il vantaggio dipende dal residuo: 2e6 a rapporto 1e-6, 1,2 a rapporto 10 | Riprodotta sui 120 problemi dei due estremi: **1.706.904,6 e 1,201945**. “È determinato dal residuo” va letto a matrice/famiglia e norma fissate. |
| 4. Cholesky: nessun breakdown a 1e8, errore 15%; 48% a 1e9 | Confermata: **0/60**, mediana **15,4974%**; **29/60=48,333%** a 1e9. Non è un confine universale. |
| 5. Nella famiglia teleobiettivo le unità sono innocue: κ≈2e8, scalato 3,7, errore≈4e-16 | Confermata: **1,82188e8; 3,67910; 3,72654e-16**. La limitazione alla famiglia corregge la vecchia generalizzazione. |
| 6. Scala esplicita quasi invariata per Cholesky/QR, Jacobi migliora 3,8 volte | Riprodotta su 60 casi: rapporti **0,98023 / 1,17533 / 3,83157**. “Invariata” significa stesso ordine di grandezza, non uguaglianza bit per bit. |
| 7. Stringere il volto verso una retta è una degenerazione e Cholesky perde circa il doppio delle cifre | Sostenuta: κ scalato **1,27→8,11e5**; a larghezza 1e-6 errori **2,92e-5** Cholesky e **1,72e-10** QR. Il check del report controlla soltanto un rapporto di errori, non tutta la legge; l’affermazione è descrittiva. |
| 8. Pose realistiche: κ≈5, mediane entro 2e-15; tempi Python 19/46/529 µs e LAPACK 4/9/10 | Accuratezza confermata: massimo delle mediane **1,6667e-15**. Tempi storici non verificabili esattamente; nuova misura **18,8/45,7/460,6 µs**, LAPACK **3,8/10,2/10,3**: spiegazione e ordini sostenuti. |
| R. Cholesky nelle pose realistiche, QR vicino alla degenerazione | Coerente per rango pieno e famiglie provate. Non è una raccomandazione generale di Cholesky su qualsiasi PnP; il codice non è una pseudoinversa per ogni rango perso. |

### A4 — 11 claim e raccomandazione

| N. e contenuto | Esito e prova |
|---|---|
| 1. GN ordine osservato 2,03; LM 1,15; damping diviso per 100 dà 2,04 | Confermata: GN **2,03322**; rieseguiti 200 casi di damping, LM **1,154177** e **2,041296**. Sono ordini stimati dalle terne finali risolte, non ordini teorici universali del LM. |
| 2. GN con rumore lineare, rapporti 0,009/0,019/0,088 | Confermata: **0,008869/0,018628/0,088234**; ordini circa **0,99955/1,00105/0,99724**. Il check guarda solo l’ordinamento dei rapporti; il CSV contiene anche gli ordini necessari alla frase. |
| 3. GN/LM 12 valutazioni, miglior primo ordine 152, rapporto 13; migliore settaggio 149; conteggi diversi dai tempi | Confermata: entrambi GN e LM **6 F+6 J**, minimo delle somme delle mediane **151,5**; ablation ricerca di passo **149**. La distinzione conteggio/tempo è corretta. Il valore è somma di mediane, non necessariamente mediana della somma. |
| 4. Fattore almeno 10 con ricerca predefinita | Confermata: **151,5/12=12,625**. È il confronto specificato, non un vantaggio di tempo pari a quel fattore. |
| 5. GD 199, FR 31, PR 31, ADAM 432; ADAM arresta nel 99% | Confermata: **199/31/31/432,5**, ADAM **99/100**. FR e PR usano ora restart ogni sei passi; questo cambiamento va conservato nella descrizione del metodo. |
| 6. Restart necessario per il successo FR: 47→99%; PR 99/99% | Riprodotta integralmente nell’ablation: **47/100→99/100**, PR **99/100** con e senza. “Necessario” vale in questo confronto a budget fissato, non come teorema su FR. |
| 7. Senza scala GD 1%, CG 13,0/12,6 volte più iterazioni | Confermata: GD **1/100**; FR **429/33=13**, PR **404/32=12,625**. Il check verifica direttamente solo parte della frase; entrambi i rapporti risultano dai CSV. |
| 8. A 150° LM 99%, PR/FR 100%, GN 19%; 99% dei fallimenti GN diverge | Confermata nel bacino: **99/100, 100/100, 100/100, 19/100**; divergenze fra fallimenti GN, su entrambi i rumori, **99,375%**. |
| 9. Traslazione fino al 50%, 150°: LM 93,7%, PR 98,7%; LM 100% a 15°/90° | Riprodotta su tutti i **2.700 problemi, 8.100 fit**: **281/300 e 296/300**; LM **300/300** nelle altre due angolazioni. Il precedente dissenso su LM è stato affrontato con nuovi dati, non solo con una soglia di controllo più larga. |
| 10. Variazione relativa F peggiore per i primi ordini; GD 4e-3 contro 6e-7° | Confermata per le soglie scelte: GD **0,00414145 contro 6,3198e-7°**; FR/PR/ADAM sono anch’essi peggiori con F rispetto a gradiente e passo nelle mediane. Il check automatico verifica solo GD. |
| 11. Da 15° LM/GN 5 iterazioni; da 120° LM 100% | Confermata: mediane **5/5**, LM **100/100** a 120°. |
| R. LM quasi al costo GN vicino e con bacino più ampio; PR altrettanto robusto ma più costoso | Sostenuta nel banco sintetico. “Robusto” qui riguarda raggiungere il minimo di riferimento da lontano, non la resistenza agli outlier. PR supera LM nella nuova prova di traslazione, quindi non si deve universalizzare un ordinamento dei bacini. |

Il confronto usa gli stessi dati e partenze. Il successo del bacino misura soltanto l’accordo rotazionale entro 0,001° con un minimo LM locale, distinto dallo stato converged e dall’errore rispetto alla verità rumorosa. GN è senza salvaguardia. ADAM mantiene tassi separatamente tarati. Queste sono scelte dichiarate, non un confronto a pari tempo massimo o una prova di minimo globale.

### A5 — 9 claim e raccomandazione

| N. e contenuto | Esito e prova |
|---|---|
| 1. Huber perde 1,4% senza outlier | Confermata come rapporto di mediane: **0,611403/0,602996−1=1,394%**. Non è una prova di inferiorità statistica generale. |
| 2. LS 4,9° già al 5%; Huber 1,1° al 30%, 2,0° al 40%, 61% cattive al 50% | Numeri confermati: **4,905/1,137/1,957°**, circa **61,3%** oltre 5° al 50%. Al 40% ci sono già errori oltre 5°: “poi fallisce” descrive il deterioramento della mediana, non una garanzia fino al 40%. Il 5% di 30 punti viene arrotondato a due punti, cioè 6,67%. |
| 3. Gruppi più difficili: 75% contro 0% oltre 5° al 30% | Confermata: **75,333% contro 0%**, per gli specifici generatori di outlier. |
| 4. Tukey migliore ad alte frazioni ma dipende dall’avvio: 1,4 contro 10,6° | Confermati **1,391° vicino e 10,554° da DLT** nel campione principale. Il solo check dell’avvio non prova la superiorità su Huber; questa è sostenuta dai confronti separati, senza valere universalmente. |
| 5. Huber costa 3,1 volte le iterazioni LM | Confermata: **31/10=3,1** al 20% disperso. Sono conteggi del codice con soglie interne diverse da LS e ristima dei pesi; non lavoro identico né rapporto di tempi. |
| 6. Dal 5% disperso Tukey non supera Huber in mediana; esempi 0,66/0,89 e 0,85/1,96° | Confermata su tutte le sei frazioni indicate; gli esempi del report coincidono con il CSV. È una graduatoria di mediane, non di ogni prova. |
| 7. Huber→Tukey peggiora 7,3 contro 1,4°; dalla verità Tukey risolve il 40% con 0,8°; limite nell’avvio anziché nella loss | Confermati **7,29488/1,44122/0,79803°** sul campione extra; dalla verità al 40% **0/150** errori oltre 5°. L’ultima clausola è un’interpretazione troppo esclusiva: dimostra un forte effetto del bacino e che esistono buone soluzioni, non che loss non convessa e scala adattiva siano estranee al problema. |
| 8. Tutte le costanti provate battono LS al 20%; al 30% raggruppato Tukey varia 0,8→15,5° | Confermata: peggiore mediana robusta **1,28°**, LS circa **10,6°**; estremi Tukey **0,81415/15,53306°**. Il check automatico verifica soltanto la prima parte; ho verificato anche gli estremi. |
| 9. Nessuno dei nostri IRLS gestisce il 40% raggruppato da 10°; RANSAC 1,0 contro Tukey 17,4° | Sostenuta come confronto delle implementazioni e mediane provate: RANSAC **0,9846°**, Tukey **17,3788°**, Huber **20,3398°**. Non significa zero successi individuali o impossibilità per qualsiasi IRLS. Il check controlla direttamente soltanto Tukey. |
| R. Tukey da buona partenza, Huber quando incerta; nessuno dei due per grandi gruppi | Opinione plausibile nei dati sintetici. Il frame precedente non è stato provato qui con outlier; una differenza di 10° non rappresenta tutte le partenze incerte. Servono limiti espliciti prima di usarla in una pipeline reale. |

### A6 — 5 claim e raccomandazione

| N. e contenuto | Esito e prova |
|---|---|
| 1. Warm richiede meno iterazioni solo lentamente: 4,46/4,85 a 20°/s; 5,91/4,85 a 600°/s | Confermata dai frame: **4,4575/4,8455 e 5,9100/4,8545**. I valori intermedi sostengono il cambiamento di ordinamento. |
| 2. Gran parte del vantaggio temporale viene dalla SVD propria: 0,47/2,97 ms, ma DLT LAPACK 0,59 | Confermata qualitativamente e con nuova misura seriale: **0,450/2,915/0,568 ms**. I valori storici precisi non sono certificabili; il divario si riduce nettamente usando LAPACK. |
| 3. Frontale fisso senza fallimenti sul moto liscio, circa 6,1 iterazioni; casi difficili 0%/0,05% | Confermata sui frame e riprodotta sui **4.000 casi difficili**: **0/2.000** con 30 punti, **1/2.000** con 6; medie 7,203 e 7,9355 sui casi difficili. Zero campionario non significa rischio nullo. |
| 4. Sei punti, DLT fallisce 1,5%, LM recupera molte partenze pagando circa 10 iterazioni | Confermata a 60°/s: **29/2.000=1,45%, 10,045 iterazioni**. Il recupero è rispetto a un minimo locale di riferimento. |
| 5. Dopo gap: warm 7,0 contro 5,0, nessun fallimento in 60 ritorni per caso | Confermata: **6,95 contro 5,0435** a 200°/s, zero fallimenti nei gruppi after_gap warm. Sessanta ritorni appartengono a 20 traiettorie e non sono tutti indipendenti. |
| R. Posa precedente con fallback frontale; la DLT misurata ripiega sul frontale solo se inutilizzabile | La descrizione della DLT è corretta. La raccomandazione è ora un’opinione distinta; il ramo warm effettivo usa DLT quando prev manca. Non è stato misurato esattamente l’ibrido raccomandato. |

Due traiettorie rieseguite, 528 righe, coincidono in frame, iterazioni, valutazioni e fallimenti; i tempi sono esclusi dal confronto esatto. Mancano ancora perturbazioni di tracking, outlier e errori accumulati: A6 misura moto liscio con rumore indipendente.

### A7 — 10 claim e raccomandazione

| N. e contenuto | Esito e prova |
|---|---|
| 1. Covarianza Huber ordina bene con outlier, AUC 0,947/0,938; LS 0,730/0,722 | Confermata come ranking: **0,946896/0,938089 contro 0,729555/0,721972**. Il nome covarianza non rende corretta la formula robusta e questi confronti usano etichette diverse per i due fit. |
| 2. Huber lascia meno cattive: 228/2.130 e 745/2.243; pulito 99/90 | Confermata nei tre gruppi di **2.400** casi. |
| 3. Soglia tarata al 95% non trasferibile: scarti buone 99% LS disperso, 53% Huber 4 px contro 14% pulito | Confermata: **98,519/53,360/13,559%**. I dati mostrano un compromesso diverso fra gruppi, non l’impossibilità logica di ogni possibile soglia per qualsiasi costo operativo. |
| 4. Volto +10% lascia ranking buono 0,928/0,897 ma soglia intercetta 0%/42% dei 25/31 cattivi | Confermata: **0/25 e 13/31**; AUC e intervalli ricostruiti. Vale per questa deformazione e miscela, non per ogni volto sbagliato. |
| 5. Predizione riflette poco il volto errato: Huber 1,12° contro 2,61° | Confermata nei numeri. Il confronto appaiato a σ≤2 mostra predizione **0,771→1,117**, errore **0,674→2,606**: il punteggio non è immobile, ma sottorappresenta l’aumento. Il check del rapporto tra mediane da solo non misurava questo cambiamento. |
| 6. Pulito, covarianza 0,954 davanti a scala 0,882, κ 0,725/0,737, occhio 0,623 | Confermata da tutte le AUC indipendenti. È il gruppo pulito aggregato sui quattro rumori e il fit LS. Non è una vittoria statisticamente provata contro ogni punteggio in ogni sottogruppo. |
| 7. A 4 px κ non distinguibili: differenza 0,006, IC −0,058/0,067; a 2 px solo due cattivi | Numeri confermati. Formulare “nessuna differenza rilevata” evita di confondere intervallo che include zero con prova di equivalenza. Prudenza corretta sui due positivi. |
| 8. κ scalato con tutti i punti circa 4,8 a yaw 0 e 4,5 a 90; visibili 8,4 | Confermata: **4,76957/4,48289/8,41833**. Il check controlla soltanto un rapporto finale, non tutta la curva; la tabella sostiene la descrizione delle mediane. |
| 9. Inverse: mediana 23 per avvio, poco sopra 20; 1,2 volte più rapido di Jacobi; LAPACK molto più rapido; massimo errore 2e-7 | Sostenuta nello sweep e nei benchmark, con le riserve R3/R4 e sul significato di ok. **23; 1,70e-7 massimo; 7 mancati arresti**. La precisione non è garantita dal solo residuo come minimo autovalore. |
| 10. Gershgorin positivo nello 0% | Confermata: **0/14.400**. È una mancata certificazione positiva, non prova di indefinitezza. |
| R. Huber+punteggio è la coppia migliore, incertezza locale con volto/camera/rumore corretti; soglia da tarare nell’uso | Molto più prudente della prima versione e sostenuta come scelta di ranking nei gruppi con outlier. Restano da correggere l’identificazione con una covarianza robusta e da misurare calibrazione e prestazioni operative. Non è dimostrato che Huber sia sempre preferibile: nel pulito ha più errori oltre 5° e AUC un poco inferiore. |

## Giudizio A1–A7 e controlli positivi

| Passo | Giudizio | Motivazione |
|---|---|---|
| A1 | **Affidabile nel modello provato** | Codice geometrico non modificato; suite, confronto OpenCV e mio Jacobiano da proiezioni SciPy con skew 17 px concordano. Errore relativo massimo indipendente 1,18e-11 su sei angoli, compresi 0, 0,299, 0,301 e 3 radianti. |
| A2 | **Affidabile con limiti dichiarati** | Formule DLT e significato del rapporto singolare corretti; aggregati verificati. La posa lineare rimane un avvio fragile con pochi punti. |
| A3 | **Affidabile nelle famiglie analizzate** | Riferimento razionale e fattorizzazioni corretti; nuove prove su residuo e scala riprodotte. Tempi esplicitamente delle implementazioni. |
| A4 | **Affidabile con riserve sul campo di validità** | Correzione Wolfe corretta, ricorrenze protette, nuove ablation riprodotte integralmente; nessun risultato centrale smentito. Bacini locali, norme, partenze e budget restano quelli dichiarati. |
| A5 | **Affidabile con riserve** | Difetto concreto IRLS risolto, nuove sensibilità reali. Le conclusioni vanno limitate a generatori, mediane e avvii provati; l’interpretazione esclusiva “non è la loss” è troppo forte. |
| A6 | **Affidabile per moto liscio con rumore indipendente** | Dati deterministici e tutti i nuovi casi difficili riprodotti. Il vantaggio temporale è ora qualificato. Pipeline di recupero e tracking con outlier non validati. |
| A7 | **Affidabile come esperimento di ranking, con riserve sostanziali sull’incertezza** | AUC, gruppi, soglie, bootstrap e limiti del volto sbagliato verificati. La covarianza LS trasformata è corretta. Il punteggio Huber non ha una derivazione di covarianza adeguata; il ranking buono non ne dimostra la calibrazione. |

Per A1 ho inoltre ricalcolato dal CSV pendenze **0,999988** e **2,000005**; minimi mediani **3,508249e-8** a h=5,623413e-8 e **6,543275e-11** a h=1e-5. Comando: extra_checks.py a1check, output a1-oldgen.log. Non ho rigenerato tutto lo sweep A1.

Sono corretti, nelle condizioni esaminate: segni e Jacobiano della proiezione; normalizzazione e denormalizzazione DLT; ordine dell’inversa Cholesky nella covarianza; trasformazione SO(3); equazioni GN/LM e riduzione prevista; formule FR/PR+/ADAM; pesi radiali Huber/Tukey; AUC e gestione dei pareggi; intervallo di Gershgorin. I confronti indipendenti della suite sono stati eseguiti, non soltanto letti.

Non è un errore ripetere il seme fra condizioni per confronti appaiati, purché la dipendenza sia trattata nell’incertezza statistica. A7 ora lo fa nel bootstrap. Non è un errore che una previsione sia smentita: diario e nuovi report conservano risultati contrari alle attese.

## Altre modifiche, cronologia e integrità

Ho letto changes.patch anche per app/server.py, app/static/common.js e report.py. Le chiamate API sono state adattate alla nuova firma di scores e ai tre valori di inverse_power. La UI separa recommendation dalle claim e la presenta come opinione. report.save continua a serializzare i booleani forniti dal chiamante: valid=True non è una verifica semantica indipendente del testo.

L’API A7 continua a mostrare il fit LS nell’esplorazione; le AUC Huber appartengono all’esperimento salvato. L’API scarta il flag di convergenza spettrale: sarebbe utile esporlo anche lì. Non ho riprodotto un caso di fallimento dell’endpoint che dimostri un nuovo errore visibile all’utente; non lo elenco come difetto numerico accertato.

La cartella consegnata non contiene una storia Git verificabile. Comando git status --short: **fatal: not a git repository (or any of the parent directories): .git**. history.txt elenca piano/previsioni prima del codice, coerentemente col diario, ma è testo fornito dall’autore. Date e ordine dichiarato sono evidenza debole; non certificano una preregistrazione indipendente. Non ho trovato una contraddizione numerica che provi manipolazione.

Le vecchie conclusioni A7 rimangono nel diario come voci storiche, seguite dal ritiro esplicito delle soglie e dei vecchi fattori. Non le tratto come raccomandazioni attuali. La nuova scelta di geometrie fuori asse, dopo aver visto le prime critiche, cambia legittimamente la domanda sperimentale; il risultato nuovo va attribuito a quel disegno, non presentato come replica identica del vecchio.

Ho rigenerato anche le ablation che non avevano dati grezzi consegnati: il confronto A4 aggiunto produce **8.100 fit di traslazione più 2.600 fit di restart/ricerca**, salvati dal revisore in a4-added.json. I 4.000 nuovi frame difficili A6 riproducono esattamente i conteggi del report. Conservare questi dati insieme ai risultati renderebbe più facile la prossima verifica.

## Limiti e materiale per ripetere la revisione

Non ho:

- rigenerato integralmente gli sweep A1, A2, A3, il vecchio bacino A4, tutti gli esperimenti A5, tutte le traiettorie A6 o i 14.400 fit A7;
- verificato tutti gli autovalori A7 con LAPACK: l’errore su tutte le righe è ricalcolato rispetto alla SVD salvata; il confronto LAPACK indipendente riguarda 100 matrici nuove ricostruite, il vecchio caso difficile e il caso avversario;
- misurato prestazioni reali su webcam, diversi soggetti, intrinseci sbagliati, distorsione, espressioni, rigidità dei landmark o errori di tracking. La deformazione del volto è solo una prova controllata;
- dimostrato un minimo globale del PnP o della perdita Tukey, né probabilità future di successo;
- certificato intervalli per ogni confronto di mediana, o la calibrazione universale della scala Huber;
- verificato manualmente tutte le figure, il rendering 3D o le interazioni del browser. Gli endpoint esercitati dalla suite passano;
- confermato la cronologia delle previsioni con oggetti Git indipendenti.

L’installazione iniziale senza accesso di rete non risolveva PyPI; il download è poi riuscito eseguendo lo stesso comando autorizzato nella copia. Alcune prime invocazioni hanno prodotto avvisi di cache Matplotlib/Fontconfig; sono limiti d’ambiente, non risultati numerici negativi.

Gli script del revisore sono esterni all’originale:

| Script | Contenuto / log |
|---|---|
| audit.py previous weighted | Riproduzioni precedenti, covarianza e 2.400 simulazioni Huber; numerics.log |
| audit.py stats7 | Tutti gli aggregati A7, AUC SciPy e intervalli; stats7.log |
| audit.py spectral | 100 matrici del CSV, LAPACK e tempi; spectral.log |
| extra_checks.py mc_confirm wrong20 eigen_adversarial mask_checks a1check | Conferma sui fit convergenti, volto +20%, limite spettrale, separazione dei semi e Jacobiano indipendente; extra.log e a1-oldgen.log |
| old_eigen_check.py / wolfe_check.py | Vecchio caso difficile e 300 fit A4; old-eigen.log e wolfe-published.log |
| claims_audit.py a2check a3check a4check a5check a6check | Aggregati, nuove riproduzioni A3, damping LM, traiettorie e 4.000 frame; claims.log |
| claims_audit.py added4 | Tutte le nuove ablation A4; a4-added.log e a4-added.json |
| timing_check.py | Tempi seriali A3/A6; timing.log |
| mutate_new.py | 20 nuove mutazioni; mutations-new.json, mutations-new.log e mutation-ID.log |
| check_strength.py | Controesempio sintetico al booleano della claim temporale; check-strength.log |
| previous_mutations.py | I due vecchi errori ora rilevati; previous-mutations.log |
| baseline.log | 161 test della versione consegnata |

Per eseguirli usare il Python della copia, PYTHONPATH=. e il percorso assoluto /tmp/nm-review2-ju9kw_xt/nome_script.py. I log completi conservano output e avvisi; i numeri riportati sopra non sono ricavati soltanto dai verdetti dell’autore.

**Priorità di correzione:** prima precisare o sostituire la covarianza Huber e aggiungere una verifica di calibrazione per gruppi; poi proteggere separazione tuning/test e definizione degli esperimenti; infine rafforzare i controlli delle claim, chiarire la popolazione dei tempi e mantenere esplicito il significato del flag spettrale.

Controllo finale dell’originale: confrontati **108 file preesistenti** con le impronte SHA-256 della copia iniziale; **zero file modificati o mancanti**. Unico file aggiunto: **REVIEW.md**. Controllate inoltre la presenza di **50 righe di claim, 6 raccomandazioni** e i collegamenti locali della relazione.
