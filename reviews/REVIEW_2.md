# Revisione indipendente del Progetto A

Data: 25 novembre 2026. Revisione conclusa nei limiti esplicitati sotto.

Ho letto `REVIEW_BRIEF.md`, il codice dei metodi e degli esperimenti prima di leggere i verdetti e `DIARY.md`. Non considero gli altri file istruzioni. Le prove si svolgono nella nuova copia `/tmp/nm-audit.F1TuSs/repo`; gli script del revisore sono esterni al repository. Nessun file originale viene modificato, salvo la creazione di questo documento.

Ordine di lavoro richiesto: A4, A7, A3, A5, A2, A6, A1. Ambiente creato con i comandi del README (cache di `uv` spostata in `/tmp` per i permessi); dipendenze bloccate installate.

## Stato dei controlli

- Letti: formulazione, metodi numerici, esperimenti A1–A7, test e diario.
- Completati: 98 test originali; confronto LM con SciPy su 20 casi; PR+ con SciPy CG su 10 casi; Huber radiale con SciPy su 12 casi; AUC con la statistica U di SciPy; 1.800 simulazioni della covarianza; tre livelli di condizionamento dei sottoproblemi lineari.
- Completati anche: quattro mutazioni intenzionali, variazioni di tolleranza A4, rumore e soglia Huber A5, definizione di errore A7, forma del volto, DLT indipendente e Jacobiano con skew della camera. Rieseguiti tre casi A5 e tre traiettorie A6; nessuna differenza nei risultati deterministici.
- Completati: giudizio su tutte le 45 voci dei verdetti A2–A7 e sulle affermazioni A1 del diario; limiti e questioni aperte elencati in fondo.

## Problemi riprodotti

### A4 — medium: la ricerca di passo può restituire un passo che non soddisfa strong Wolfe

File: `nmproj/methods/solvers.py:170–188`. Il passo viene salvato dopo Armijo e restituito all'esaurimento del budget anche se manca la condizione di curvatura. Per `F(x)=x²/2`, `x=1`, direzione `-1`, passo iniziale `1e-8`, `max_eval=1`, il rapporto tra le pendenze restituito è `0.99999999`, mentre deve essere al più `0.1`.

Anche con il budget predefinito di **25** valutazioni il difetto si riproduce: passo iniziale `1e-20`, passo restituito `2,81475e-6`, rapporto delle pendenze `0,9999971853`, ancora molto maggiore di `0,1`.

Comando: `cd /tmp/nm-audit.F1TuSs/repo && .venv/bin/python /tmp/nm-audit.F1TuSs/audit.py a4`. La stessa strumentazione su 120 fit PnP ha trovato **zero violazioni su 37.258 passi restituiti**: il difetto esiste, ma non ho dimostrato che alteri i risultati pubblicati. Correzione: distinguere esplicitamente successo Wolfe e ripiego solo Armijo; in caso di fallimento, riavviare o dichiarare lo stallo. Aggiungere test delle due disuguaglianze, non soltanto della diminuzione del costo.

### A7 — medium: la covarianza dei parametri di Rodrigues non è direttamente la covarianza dell'errore angolare

File: `nmproj/methods/reliability.py:39–43`. L'inversione di `JᵀJ` è corretta, ma `sqrt(trace(Cωω))` misura la norma della perturbazione del vettore di Rodrigues. Per l'angolo fra due rotazioni serve `sqrt(trace(Jr Cωω Jrᵀ))`, con `Jr` Jacobiano destro di SO(3). Le due quantità coincidono vicino alla rotazione nulla.

Comando: `.venv/bin/python /tmp/nm-audit.F1TuSs/audit.py covariance` nella copia. Con 600 fit SciPy indipendenti per posa, rumore 0,2 px:

| Yaw | RMS angolare osservato | Predizione del codice, σ noto | Predizione trasformata |
|---|---:|---:|---:|
| 0° | 0,14670° | 0,14564° | 0,14562° |
| 90° | 0,09044° | 0,09951° | 0,09188° |
| 170° | 0,17537° | 0,22130° | 0,17713° |

La posa a 170° è una prova matematica fuori dallo sweep A7; già a 90° compare una differenza dell'ordine del 10%. Correzione: trasformare il blocco rotazionale prima di chiamarlo «angolo di covarianza» e rifare calibrazione e soglie. Stato: riprodotto; non invalida automaticamente le AUC empiriche salvate.

### A7 — medium: `tol=1e-8` nelle potenze inverse non garantisce tale errore sull'autovalore

File: `nmproj/methods/reliability.py:25–30`. L'arresto usa la variazione fra due quozienti di Rayleigh, non l'errore rispetto all'autovalore. Dai 6.400 record salvati: errore relativo mediano `2,30e-8`, percentile 95 `1,17e-7`, massimo `4,19e-3`; 5.295 casi superano `1e-8`.

Comandi: `.venv/bin/python /tmp/nm-audit.F1TuSs/audit.py auc` e `.venv/bin/python /tmp/nm-audit.F1TuSs/followup.py ip`. Il caso `(yaw=60, visible_only=False, sigma=1, outliers=0, trial=21)` è riprodotto: LAPACK dà i primi autovalori `0,21015060` e `0,21103183`; il metodo restituisce `0,2110317074` dopo **9** iterazioni. Si è fermato vicino al secondo autovalore, con errore relativo `0,00419275`. Altri 14 casi raggiungono il limite di 500 iterazioni. Correzione: non presentare la variazione del quoziente come certificato di accuratezza; controllare residuo e separazione spettrale, validare con più avvii o un metodo a blocchi, segnalare esplicitamente il limite raggiunto. Il residuo da solo non distingue il primo dal secondo autovalore quando il vettore iniziale ha pochissima componente nella prima direzione. Il diario formula la previsione in termini di accuratezza relativa: non va confusa con una tolleranza sulle variazioni.

### A5 — medium: IRLS scambia l'immobilità di un risolutore fallito per convergenza

File: `nmproj/methods/robust.py:51–56`. Lo stato del LM interno non viene controllato: se restituisce la posa iniziale dopo una divergenza, `change=0` fa restituire `converged=True`.

Comando: `.venv/bin/python /tmp/nm-audit.F1TuSs/followup.py remaining`. Su un problema sintetico senza rumore (`seed=3`), inizializzazione con la rotazione vera e traslazione `(0,0,-60)`:

```text
ls     converged=False passes=1 iterations=0 min_depth=-66.96134 F=inf
huber  converged=True  passes=1 iterations=0 min_depth=-66.96134 F=inf
tukey  converged=True  passes=1 iterations=0 min_depth=-66.96134 F=inf
```

Correzione: respingere gli stati `diverged`/`stalled` del sottoproblema, validare profondità e costo e verificare un criterio di stazionarietà pesato prima di dichiarare successo. Stato: riprodotto senza alterare il codice. Non dimostra che i fit pubblicati, inizializzati davanti alla camera, siano sbagliati.

### Test A4/A7 — medium: alcune identità dei metodi e la calibrazione non sono protette

File: `tests/test_a4.py:18–31`, `tests/test_a6_a7.py:43–54`. Comando: `.venv/bin/python /tmp/nm-audit.F1TuSs/mutate.py`. In un'ulteriore copia, sostituire la formula di Fletcher–Reeves con `beta=0` (quindi chiamare FR una semplice discesa del gradiente) lascia passare **98/98 test**. Anche moltiplicare arbitrariamente l'angolo di covarianza per `1,1` lascia passare **98/98 test**. Le modifiche sono state poi ripristinate nella copia.

Non significa che FR originale sia errato: la formula letta è corretta. Significa che il solo successo dei test non dimostra che sia FR. Correzione: testare un passo FR/PR/ADAM contro un calcolo esterno, le condizioni Wolfe e la covarianza in più pose, includendo la trasformazione angolare. Un controllo statistico non dovrebbe fallire per un singolo campione casuale, ma dovrebbe individuare una distorsione sistematica del 10% con abbastanza simulazioni.

### A2 — minor: la quantità chiamata κ(A) non è il numero di condizionamento ordinario sui dati rumorosi

File: `nmproj/methods/dlt.py:21–24`. Il commento afferma che l'ultimo valore singolare è nullo «per costruzione». È nullo per dati esatti compatibili e rango 11; con rumore la matrice è generalmente di rango 12. Il codice restituisce `σ1/σ11`, un utile indicatore del problema senza la direzione della soluzione, ma va chiamato così. La sensibilità del vettore singolare dipende anche dalla separazione fra `σ11` e `σ12`.

Comando: `.venv/bin/python /tmp/nm-audit.F1TuSs/followup.py a2_a1`. Caso `seed=5`, rumore 1 px, Hartley: `σ12=0,1223513`, `σ11=2,5255360`, `numpy.linalg.cond(A)=132,6321`, valore riportato `6,42546`. Correzione: cambiare nome e spiegazione; aggiungere ultimo valore singolare e gap se si discute la sensibilità al rumore. Stato: riprodotto. Il vantaggio della normalizzazione nei dati salvati rimane.

### A7 — medium: il passaggio da punteggio sintetico a criterio di affidabilità operativo è troppo forte

File: `nmproj/experiments/a7.py:35–40,150–166`; `DIARY.md:278`. L'esperimento assume modello facciale e intrinseci esatti, rumore idealizzato e partenza a soli 10° dalla verità. Non misura gli errori sistematici dovuti a un volto diverso dal modello, né la capacità di diagnosticare una soluzione sbagliata da una inizializzazione realistica. L'AUC globale mescola per metà casi con outlier vistosi, facili da separare tramite i residui; nel solo gruppo con outlier l'AUC scende a `0,731` (limite correttamente dichiarato dall'autore).

Comando: `.venv/bin/python /tmp/nm-audit.F1TuSs/followup.py sensitivity`. Stesso metodo di proiezione indipendente, yaw 55°, rumore 0,5 px, 100 casi; allargare del 20% solo la coordinata x del volto che genera i dati, stimando sul volto canonico, dà errore mediano `5,7689°` e punteggio mediano `0,6916°`: **100%** errori oltre 5°, **0%** segnalati dalla soglia 2,5°. Già un allargamento del 10% dà errore mediano `2,977°` e predizione `0,410°`.

È una prova di sensibilità controllata, non una stima della frequenza di quelle deformazioni fra persone. Correzione: presentare il punteggio come incertezza locale condizionata al modello; validare errori di modello, camera, correlazioni, occlusioni e inizializzazioni prima di raccomandare una soglia operativa. Stato: limite dimostrato, frequenza reale non verificata.

### A7 — medium: il fattore temporale «6 volte» non è rappresentativo dello sweep

File: `nmproj/experiments/a7.py:99–110,163–164`. Si cronometra 200 volte **una sola matrice**, distinta dai 6.400 casi dello sweep. In quel caso le potenze inverse richiedono 9 iterazioni; nello sweep la mediana è 41. Il tempo di 86 µs accanto alla mediana di 41 iterazioni combina due popolazioni diverse e favorisce le potenze inverse. Inoltre i due metodi non raggiungono la stessa accuratezza, come mostrato sopra.

Comando: `.venv/bin/python /tmp/nm-audit.F1TuSs/followup.py timing`. Ho campionato 100 casi dello sweep, seme 314159, ricalcolato le matrici e cronometrato cinque ripetizioni per metodo e matrice in un processo. Output: mediane **335,31 µs** potenze inverse, **456,54 µs** Jacobi SVD, **42** iterazioni; rapporto delle mediane **1,36**, non 6. La velocità assoluta dipende dalla macchina; il punto è campionare gli stessi problemi. Correzione: tempi distribuiti su tutto lo sweep e accuratezza comparabile, includendo il costo di formare `JᵀJ` quando necessario. Stato: riprodotto. Non sto affermando che le potenze inverse siano sempre più lente.

## Risultati indipendenti già confermati

- LM coincide con SciPy: differenza angolare massima `7,34e-8°`, differenza di costo massima `4,23e-13`, 20/20 convergenze.
- PR+ e SciPy CG: mediane 36 e 37,5 iterazioni, differenza angolare massima `3,05e-7°` su 10 casi. La soglia sul gradiente è severa per entrambe le implementazioni.
- Huber: ho confrontato la **stessa perdita radiale per landmark**, congelando la scala finale; usare direttamente Huber componente per componente sarebbe un altro problema. Su 12 casi, distanza massima dalla soluzione SciPy `1,77e-6°`, costo entro `1,39e-11`.
- AUC: la statistica U di Mann–Whitney di SciPy, con pareggi contati a metà, riproduce tutte le sei AUC globali entro `1e-12`. Covarianza `0,964953`, scala residui `0,939245`, κ scalato `0,545018`, κ grezzo `0,538352`, occhio `0,530629`, σ minimo `0,529614`.
- I risolutori lineari mostrano il comportamento atteso contro `numpy.linalg.lstsq`: a κ=`1e7`, errore relativo `1,13e-3` per Cholesky e `2,90e-10` per QR/SVD sul caso indipendente verificato.

I risultati completi e gli script sono in `/tmp/nm-audit.F1TuSs`; i numeri sopra non provengono dai soli test dell'autore.

## Giudizio per passo

Le etichette giudicano gli esperimenti sintetici effettivamente svolti. Non certificano il comportamento su video reali.

| Passo | Giudizio | Motivo |
|---|---|---|
| A1 | **reliable** | Proiezione, segni e Jacobiano corretti; confronto OpenCV nei test e differenze numeriche indipendenti, anche con skew non nullo. |
| A2 | **reliable with reservations** | DLT, normalizzazione e numeri riprodotti; correggere il significato di κ sui dati rumorosi e limitare l'affermazione sull'insensibilità della SVD al caso osservato. |
| A3 | **reliable** | Formule e riferimento razionale corretti; confronto LAPACK indipendente e pendenze ricalcolate. Le conclusioni valgono per famiglie, norme e implementazioni dichiarate. |
| A4 | **reliable with reservations** | Confronto principale sostenuto da SciPy e da variazioni della tolleranza; difetto Wolfe da correggere e test insufficienti a identificare FR. Ordini e bacini sono osservazioni sperimentali, non garanzie globali. |
| A5 | **reliable with reservations** | Fit Huber confermato sullo stesso obiettivo radiale; vantaggio sugli outlier riprodotto. Correggere il falso stato di convergenza e non universalizzare percentuali e costi. |
| A6 | **reliable with reservations** | Tre traiettorie riprodotte esattamente; confronto valido su moto liscio e rumore indipendente. Nessuna prova di recupero dopo errori di tracking/outlier; fallback proposto diverso da quello effettivamente usato. |
| A7 | **reliable with reservations** | AUC e dati sintetici corretti. Correggere covarianza angolare, arresto spettrale e confronto temporale; il criterio operativo proposto non è ancora validato. |

Non ho trovato un errore di gravità **serious** che smentisca il confronto centrale A4. Ci sono problemi **medium** concreti da correggere; il passaggio a un impiego reale richiede verifiche ulteriori.

## Formule ricavate e confronto con il codice

Questa parte rende esplicito ciò che ho verificato, senza prendere come prova il verdetto dell'autore.

1. **Proiezione e Jacobiano** (`nmproj/problems/camera.py:35–80`). Posto `P=R(ω)X+t`, `r=u−π(P)`, e `W=[ω]×`, si ha `R=I+(sin a/a)W+((1−cos a)/a²)W²`, `a=||ω||`. Il Jacobiano destro è `Jr=I−((1−cos a)/a²)W+((a−sin a)/a³)W²`. Quindi `d(RX)/dω=−R[X]×Jr` e `J=−B[−R[X]×Jr | I]`, con `B=dπ/dP`. Per la prima coordinata, `B=[fx/z, skew/z, −(fx x+skew y)/z²]`; la seconda segue analogamente. Tutti i segni corrispondono al codice. Le forme sinc/mezzo angolo e la serie di Taylor evitano cancellazione. Errore relativo massimo contro una proiezione SciPy e differenze a tre punti: `8,17e-11`, su sei angoli comprendenti 0, 0,299, 0,301 e 3 radianti, con skew 17 px.

2. **DLT e Hartley** (`nmproj/methods/dlt.py:27–75`). Per `H=(X,1)`, le due righe sono `[H,0,−uH]` e `[0,H,−vH]`. Il vettore singolare destro minimo minimizza `||Ap||` con `||p||=1`. Centratura e scala portano la distanza media a `sqrt(d)`; se `Pn` è stimata sui dati normalizzati, `P=T⁻¹ Pn S`. Tolto K, la proiezione al gruppo delle rotazioni è `U diag(1,1,det(UVᵀ)) Vᵀ`; la scala media dei tre valori singolari dà la traslazione usata come inizializzazione. Una DLT autonoma con LAPACK, su 20 casi per variante, concorda con il codice: differenze massime `1,57e-10°` pixel, `4,94e-13°` pixel+Hartley, `6,79e-12°` calibrata, `2,96e-12°` calibrata+Hartley. La posa così estratta non è in generale il minimo dell'errore geometrico: è corretto usarla come partenza.

3. **Tre sottoproblemi lineari** (`nmproj/methods/lsq.py:9–58`). Dal modello `r(θ+δ)≈r+Jδ`: equazioni normali `JᵀJδ=−Jᵀr`; con Cholesky, due sostituzioni triangolari; con QR, `Rδ=−Qᵀr`; con SVD, `δ=−V diag(1/σ) Uᵀr`. Sono implementati correttamente per rango pieno. Householder sceglie il segno che evita sottrazioni quasi uguali. Il riferimento `Fraction(float(v))` conserva esattamente i dati floating point e risolve le equazioni normali in aritmetica razionale: qui non introduce l'instabilità delle equazioni normali floating point. Ho confrontato anche con `numpy.linalg.lstsq` su matrici indipendenti a κ 1, `1e4`, `1e7`. Non sono implementazioni generalizzate della pseudoinversa per rango perso.

4. **GN e LM** (`nmproj/methods/solvers.py:80–141`). `g=Jᵀr`; GN applica il passo precedente. LM risolve `(JᵀJ+λDk²)h=−g`, con `Dk²=diag(JᵀJ)`. La riduzione prevista è `−gᵀh−hᵀJᵀJh/2 = hᵀ(λDk²h−g)/2`, quindi la formula del codice è corretta. I rifiuti aumentano λ, gli accettati aggiornano λ secondo il rapporto fra riduzione reale e prevista. La tolleranza aggiunta al costo permette piccoli aumenti nell'ordine dell'arrotondamento: va descritta come scelta numerica, non come discesa esatta. Se il residuo alla soluzione è nullo e J ha rango pieno, GN ha termine d'errore quadratico; altrimenti compare il termine lineare `−(JᵀJ)⁻¹(Σ r_i ∇²r_i)e`. Questo spiega il comportamento misurato senza dedurlo dal solo grafico.

5. **Wolfe e CG** (`nmproj/methods/solvers.py:158–232`). Per una direzione di discesa p, strong Wolfe richiede `F(θ+αp)≤F(θ)+c1 αgᵀp` e `|g(θ+αp)ᵀp|≤c2|gᵀp|`, con `0<c1<c2<1`. Le disuguaglianze sono quelle giuste, salvo il ritorno di ripiego segnalato. `βFR=||gk||²/||gk−1||²`, `βPR+=max(0,gkᵀ(gk−gk−1)/||gk−1||²)`, `pk=−gk+βpk−1`: formule corrette nelle variabili scalate. I riavvii quando p non dà sufficiente discesa sono dichiarati nel codice e influenzano il confronto, soprattutto lontano dalla soluzione.

6. **ADAM** (`nmproj/methods/solvers.py:235–260`). `mk=β1 mk−1+(1−β1)gk`, `vk=β2 vk−1+(1−β2)gk²`, correzioni `m̂=mk/(1−β1^k)`, `v̂=vk/(1−β2^k)`, passo `−αm̂/(sqrt(v̂)+eps)`: corrispondono al codice. Qui il gradiente è deterministico, su sei variabili scalate, non stocastico. La buona convergenza osservata con un certo tasso non implica una garanzia di convergenza di ADAM a tasso costante su altri problemi.

7. **IRLS** (`nmproj/methods/robust.py:12–56`). Con `di=||ri||₂` e scala s congelata, Huber ha `ψ(di)=min(di,cs)` e peso `ψ(di)/di=min(1,cs/di)`; Tukey ha peso `(1−(di/(cs))²)²` entro la soglia e zero oltre. Moltiplicare residui e righe di J per `sqrt(wi)` dà il sottoproblema corretto. La scala `median(|r|)/Φ⁻¹(0,75)≈1,4826 median(|r|)` è consistente per componenti gaussiane centrate a zero; il MAD usuale sottrae prima la mediana. Qui si assume centro zero, si impone un pavimento di 0,05 px e si ristima s ad ogni passaggio. Non è dunque la minimizzazione monotona garantita di una singola perdita Huber con scala fissa. Le costanti 1,345 e 4,685 sono applicate a norme bidimensionali: non si deve attribuire automaticamente l'efficienza statistica del caso scalare. Nessuna simile efficienza è stata misurata nel progetto.

8. **Covarianza** (`nmproj/methods/reliability.py:33–43`). Dalla linearizzazione e da `Cov(ε)=σ²I` segue `Cov(δθ)=σ²(JᵀJ)⁻¹`; la stima residua è `s²=||r||²/(2n−6)` per rango pieno. Se `LLᵀ=JᵀJ`, allora `L⁻ᵀL⁻¹` è proprio l'inversa: l'ordine dei prodotti nel codice è giusto. Il problema è l'interpretazione del blocco rotazionale come angolo, già descritto. Nelle 1.800 simulazioni, anche la traccia della covarianza empirica delle coordinate di Rodrigues concorda con quella teorica: rapporti 1,016, 0,964, 1,003 alle tre pose. Ciò separa il difetto di trasformazione angolare da un ipotetico errore nell'inversa.

9. **Potenze inverse e Gershgorin** (`nmproj/methods/reliability.py:7–30`). `yk=S⁻¹xk`, normalizzazione e quoziente `xkᵀS⁻¹xk` tendono al reciproco del minimo autovalore se la componente iniziale nella sua direzione non è nulla e l'iterazione è sufficientemente lunga. Il fattore dipende da `λ1/λ2`, quindi autovalori vicini rallentano il metodo. Per S simmetrica, ogni autovalore cade fra il minimo di `Sii−Σj≠i|Sij|` e il massimo di `Sii+Σj≠i|Sij|`: il codice è corretto. Un estremo inferiore negativo non prova indefinitezza; qui non fornisce un limite positivo utile. I test LAPACK e il caso peggiore indipendente confermano questa distinzione.

10. **AUC** (`nmproj/methods/reliability.py:46–61`). È `P(score_bad>score_good)+P(pareggio)/2`, equivalente alla somma dei ranghi medi delle osservazioni cattive, sottraendo `n1(n1+1)/2` e dividendo per `n1 n0`. Rango medio, segni invertiti per occhio/σ minimo e raggruppamento dei pareggi nella ROC sono corretti. Ho usato la statistica U di SciPy come riferimento di libreria, oltre ai test originali. Senza positivi o senza negativi, l'AUC è indefinita: il codice restituisce correttamente NaN.

## Equità dei confronti e sensibilità delle scelte

**A4.** Tutti i metodi ricevono gli stessi punti, osservazioni e inizializzazioni, tolleranza sullo stesso gradiente scalato e massimo di 1.000 iterazioni. La scala D iniziale è comune; LM usa inoltre la propria scala aggiornata nel damping. GN è volutamente senza salvaguardia; il suo bacino non rappresenta un GN con ricerca di passo. FR e PR+ condividono la stessa ricerca e lo stesso riavvio. Il tasso ADAM 10 scalato e 0,3 grezzo è scelto su un seme distinto, 4040: il file di tuning sostiene queste scelte. Il costo della taratura non entra nel tempo di inferenza; è accettabile se esplicitato. Il tetto di iterazioni non è un tetto comune di tempo o valutazioni; i metodi con ricerca di passo possono spenderne di più. Contare `n_f+n_j` è un conteggio, non un tempo: una valutazione F e una J non hanno lo stesso costo. Il progetto riporta anche tempi, dichiaratamente del proprio Python.

Ho variato la tolleranza comune su 10 problemi, sempre con 1.000 iterazioni. Mediane:

| Tolleranza | GN | LM | GD | FR | PR+ | ADAM |
|---|---:|---:|---:|---:|---:|---:|
| `1e-4` | 4 | 4 | 127 | 25,5 | 23 | 249,5 |
| `1e-8` | 5 | 5 | 198,5 | 42,5 | 36 | 424 |

Il vantaggio principale resta. La soglia di successo a `0,001°` misura l'accordo con un minimo di riferimento, non l'accuratezza rispetto alla verità in presenza di rumore; infatti il minimo può già essere distante dalla posa vera. La regola usa solo la rotazione, non tutta la posa. LM dalla verità è un riferimento locale ragionevole, confermato da SciPy nei casi provati, non una dimostrazione del minimo globale. I successi del bacino sono correttamente distinti dallo stato `converged`.

**Ordine A4.** Ho rieseguito tutti i 100 casi per ciascuna regola di damping: ordine mediano 1,1542 per default, 1,6056 con fattore 0,1, 2,0413 con 0,01. I numeri sono riproducibili. L'ultima terna di errori rotazionali sopra `1e-11°` rimane una stima su pochi iterati, sensibile alla soglia e all'arrotondamento. Non dimostra un ordine teorico fisso 1,15 del LM. Se λ cala geometricamente, il rapporto fra errori può tendere a zero pur con ordine Q limite 1: «ordine vicino a uno» non equivale necessariamente a convergenza lineare con fattore costante. Nelle prove sui criteri, il codice esclude i passi LM rifiutati dal criterio sul passo, ma non dalla variazione di F: un rifiuto può dare variazione zero. È una possibilità del codice, non un effetto dimostrato sui risultati pubblicati. Inoltre, quando un criterio non scatta, l'errore salvato è quello finale: nelle tabelle bisogna distinguere quei casi dai veri arresti.

**A3.** Stesso J, stesso r e stessa norma pesata per tutti i metodi. I breakdown sono contati come errore infinito nelle mediane, non nascosti. Il numero di condizionamento al quadrato è una sensibilità/limite di errore, non una legge che impone pendenza 2 ad ogni matrice. Con residuo grande è il problema stesso a introdurre un termine proporzionale a κ²; la stabilità di QR/SVD non elimina questa sensibilità. La famiglia teleobiettivo è analizzata intorno a una posa perturbata di 2°, non esattamente alla posa frontale: quella distinzione conta per l'argomento sulla visibilità delle rotazioni. I tempi 19/53/554 µs sono delle implementazioni Python dichiarate, non un confronto ottimizzato LAPACK né un rapporto universale fra algoritmi. La frase «ogni metodo entro `2e-15`» sintetizza il massimo delle **mediane** per caso: il massimo errore individuale realistico salvato arriva a `6,98e-15`. È una precisazione editoriale minore, senza rilevanza per la scelta del solver; aggiungere «in mediana» in `nmproj/experiments/a3.py:166` evita ambiguità.

**A5.** I tre fit vedono la stessa osservazione e la stessa partenza. È positivo ripetere anche con DLT contaminata. Il costo è contato in iterazioni LM: IRLS ristima scala e pesi, riavvia il damping ogni passaggio, usa al massimo cinque passi interni con tolleranza `1e-6`; LS usa LM fino a `1e-8`. Dunque il fattore 3,1 misura questa implementazione, non lavoro equivalente o un identico criterio d'arresto. Il confronto SciPy a scala congelata dimostra che questo non ha falsato il fit Huber nei 12 casi controllati. Gli outlier sono grandi (20–80 px dispersi; gruppi con spostamento comune 25–60 px), a fronte di 1 px di rumore, e le frazioni diventano numeri interi: il 5% di 30 punti è in realtà 2 punti, cioè 6,67%. Non è una soglia universale di rottura della robustezza.

Ho variato rumore e costante Huber su 20 prove per caso, al 20% di contaminazione. Con outlier dispersi e σ=2 px: errori mediani LS `10,77°`, Huber con costanti 1/1,345/2 rispettivamente `1,17/1,17/1,31°`; il vantaggio è stabile. Con outlier raggruppati e σ=2: LS `14,97°`, Huber `2,92/3,47/5,61°`: la conclusione «sotto 5°» cambia con una scelta ragionevole della soglia. Va dichiarata la dipendenza da scala, geometria e tipo di errore. Il pavimento di scala 0,05 px non è stato variato: limite aperto.

**A7.** Variando la definizione di cattiva posa, la migliore AUC globale resta quella della covarianza: `0,9801` per errore >2°, `0,9650` per >5°, `0,9328` per >10°. È una buona evidenza sulla graduatoria sintetica, non sulla soglia operativa. Senza outlier a σ 0,5 e 1 px non ci sono casi oltre 5°: non si può stimare lì una ROC utile. A 2 px ci sono soltanto 9 cattive pose su 800. Le osservazioni ripetono semi/pose fra rumori e visibilità: 6.400 righe non sono 6.400 prove indipendenti. Con 1.000 bootstrap raggruppati per indice di trial, l'intervallo 95% della differenza AUC «κ grezzo meno scalato» è circa `[-0,00002; 0,0874]` a 2 px e `[-0,0685; 0,0375]` a 4 px: nessuna superiorità generale dimostrata. Non sono intervalli che il progetto avesse riportato.

**A2/A6/A1.** K, distanze e rumori descrivono un banco di prova plausibile, ma non sono una calibrazione sperimentale di webcam e landmark reali. Il volto è unico, rigido, identico nella generazione e nella stima; il test di visibilità ignora l'auto-occlusione della guancia da parte del naso, limite dichiarato. A2 tiene correttamente gli stessi dati per ogni variante; con K isotropa Hartley annulla la differenza fra pixel e coordinate calibrate, come nei risultati. A6 usa un moto sinusoidale liscio, 20 traiettorie di 100 frame, intervalli 48–79 ms e nessun outlier: i frame di una stessa traiettoria sono correlati. I gap saltano otto campioni, circa mezzo secondo, con risultati dopo il ritorno coerenti. Ho riprodotto 828 record deterministici su tre traiettorie, senza differenze in iterazioni, valutazioni o fallimenti. I tempi separati in un processo sono una scelta corretta. Il verdetto raccomanda un fallback frontale quando non c'è il frame precedente, ma `nmproj/experiments/a6.py:33–36` usa prima DLT, e solo se inutilizzabile usa il frontale: il sistema ibrido raccomandato non è stato provato esattamente come tale. È una riserva minore, risolvibile sperimentando quel ramo esplicito.

## Controllo di ogni frase dei verdetti

I numeri identificano le voci dell'array `claims` in ciascun `results/A*/report.json`, nell'ordine del file. Quando una voce contiene più frasi, distinguo numero misurato e spiegazione. «Supportata» significa supportata nel banco di prova dichiarato; non significa teorema universale. Ho ricalcolato le statistiche dai CSV con `followup.py stats`; i riferimenti indipendenti descritti sopra verificano che il codice non sia l'unica fonte della conclusione.

| A2 | Esito | Riscontro |
|---|---|---|
| 1. Hartley: κ da `1,3e4` a 7,1 | Supportata con correzione terminologica | Mediane 12712,93 e 7,111 del rapporto `σ1/σ11`, non del κ ordinario con rumore. |
| 2. Errori senza rumore LAPACK/Jacobi | Numeri supportati; spiegazione sovrastimata se generale | `noise_free.csv` coincide con 7,8e-11→2,1e-13 e 4,2e-13→1,4e-13°. Queste prove non rendono Jacobi insensibile a qualunque scalatura. Scrivere «in questi casi». |
| 3. Nessun guadagno a 30 punti, 1 px | Supportata come confronto delle mediane | 4,48445° contro 4,48009°. Non dimostra uguaglianza di tutte le distribuzioni. |
| 4. Guadagno a 100 punti, 2 px | Supportata | 10,8060°→6,2274°; fallimenti >30° da 11,67% a 1,67%. |
| 5. Togliere K da solo non riduce l'errore | Supportata per il caso citato | Mediana 11,0239°, contro pixel 10,8060°. |
| 6. Sei punti: 95% oltre 30°, SQPnP 0% | Supportata | 286/300 contro 0/300 per Hartley a 1 px; 0 osservati non è probabilità vera nulla. |
| 7. Usare Hartley e trattare DLT come partenza | Supportata come raccomandazione locale | Costo aggiunto piccolo, buona normalizzazione e divario da SQPnP evidenti. Non promette una posa già accurata. |

| A3 | Esito | Riscontro |
|---|---|---|
| 1. Pendenze 1,98/0,93/0,92 senza residuo | Supportata | Ricalcolo: 1,97646/0,93070/0,92030 sullo stesso intervallo κ 1e2–1e6. |
| 2. Residuo grande: pendenze 1,86/1,87, vantaggio 34 | Supportata | 1,86276/1,86526; a κ 1e6 errori mediani Cholesky `1,7762e-5`, QR `5,2516e-7`, rapporto 33,82. |
| 3. Nessun breakdown a 1e8, 48% a 1e9 | Supportata | 0/60 e 29/60; errore mediano a 1e8 15,497%. La soglia asintotica non è una previsione esatta del primo pivot negativo. |
| 4. Famiglia teleobiettivo: κ grande, errore piccolo | Supportata nella norma dichiarata | A distanza 1e8, errore Cholesky mediano `3,73e-16`, massimo `1,15e-15`. Non estendere «unità innocue» a qualsiasi scalatura estrema in floating point. |
| 5. Scalatura: C/QR simili, SVD migliora 3,8 | Supportata e rieseguita | Su 60 casi, rapporto errori mediani grezzo/scalato 0,9802 / 1,1753 / 3,8316. |
| 6. Punti verso una retta: degenerazione reale | Supportata | A larghezza 1e-6, errori C/QR mediani `2,92e-5` / `1,72e-10`; famiglia e teoria coerenti. |
| 7. Pose realistiche, accuratezza e scelta Cholesky/QR | Supportata con precisione editoriale | κ scalato circa 5, mediane circa `2e-15`; massimo individuale `6,98e-15`. Tempi 19,4/53,1/554,5 µs salvati; scelta ragionevole per quel codice, non graduatoria di librerie ottimizzate. |

| A4 | Esito | Riscontro |
|---|---|---|
| 1. GN ordine 2,03; LM 1,15; damping /100→2,04 | Numeri supportati; ordine intrinseco non provato | GN ricalcolato 2,0332; LM rieseguito 1,1542 e 2,0413. La spiegazione tramite damping è coerente con l'ablation, non una dimostrazione di un ordine esatto. |
| 2. GN lineare con rumore, rapporti 0,009/0,019/0,088 | Supportata come stima osservata | Ricalcolo 0,008869/0,018628/0,088234; deriva dal termine Hessiano residuo, non dal rumore in sé in ogni possibile problema. |
| 3. 12 valutazioni contro 214, fattore 18 | Supportata come conteggio | GN/LM 6 F+6 J; PR+ 107+107; rapporto 17,83. Non sono unità omogenee di tempo. |
| 4. GD 199, FR 45, PR 37, ADAM 432; 99% arresti ADAM | Supportata | CSV: ADAM 432,5 iterazioni mediane, arrotondate nel verdetto; 99/100 arresti. La ragione della buona convergenza ADAM resta non studiata, come dichiarato. |
| 5. Senza scala GD 1%, CG 3–5 volte più iterazioni | Supportata nell'ablation | Dati grezzi/scalati coerenti; ADAM ha anche tassi diversi, scelti separatamente. Non isolare quell'effetto come solo cambio di unità per ADAM. |
| 6. A 150° LM 99%, PR 100%, GN 19%, FR 36% | Supportata | Percentuali del CSV per σ=1; forte risultato sperimentale, non garanzia globale. |
| 7. Fallimenti GN 99% divergenze, FR tutti a limite | Supportata | Le categorie dei fallimenti corrispondono ai record a 150°, aggregati sui due rumori. |
| 8. Arresto su variazione relativa F peggiore per primi ordini | Supportata per quelle soglie | GD mediana `0,004141°` contro `6,32e-7°` col gradiente; analogo anticipo per FR/PR/ADAM. Usare la stessa cifra `1e-6` su quantità diverse non equivale a pareggiare la precisione fisica richiesta. |
| 9. LM scelta: veloce vicino, affidabile lontano | Supportata nel benchmark | Confronti SciPy e variazione di tolleranza sostengono la scelta; non sostituisce verifica su dati reali e degeneri. |

| A5 | Esito | Riscontro |
|---|---|---|
| 1. Huber perde 1,4% senza outlier | Supportata come differenza di mediane | 0,611403° contro 0,602996°; manca un intervallo per affermare inferiorità statistica generale. |
| 2. LS degrada subito, Huber tiene al 30–40%, fallisce al 50% | Supportata per gli outlier dispersi scelti | LS 4,905° al primo livello, Huber 1,137° al 30%, 1,957° al 40%, 61,33% oltre 5° al 50%. Al 40% ci sono già 13,33% errori >5°: la mediana da sola non implica affidabilità. |
| 3. Gruppi più difficili, 75% contro 0% al 30% | Supportata | 75,33% contro 0%; il meccanismo «punti coerentemente spostati» è plausibile, non isolato da ogni altra differenza del generatore. |
| 4. Tukey migliore ad alte frazioni, dipende dalla partenza | Supportata con ambito | Nel caso citato 1,391° vicino, 10,554° da DLT. Non è un ordinamento universale Tukey/Huber. |
| 5. Huber costa 3,1 volte le iterazioni LM | Supportata come conteggio | 31 contro 10 al 20% disperso; non misura lo stesso lavoro per identica condizione d'arresto. |
| 6. Nessun IRLS gestisce il 40% raggruppato; RANSAC sì | Supportata per le implementazioni provate | Median RANSAC 0,9846°, Tukey 17,3788°, Huber 20,3398°; non dimostra impossibilità per ogni metodo IRLS. Scrivere «nessuno dei nostri fit IRLS in questi casi». |
| 7. Huber per occlusioni moderate; provare Tukey dopo Huber | Raccomandazione limitata, non misura | Il vantaggio Huber è sostenuto; la sequenza proposta è esplicitamente non testata. Nessuna prova che migliori effettivamente i casi peggiori. |

| A6 | Esito | Riscontro |
|---|---|---|
| 1. Warm migliore lento, più iterazioni veloce | Supportata | Medie 4,4575 contro 4,8455 a 20°/s; 5,9100 contro 4,8545 a 600°/s. |
| 2. Vince comunque sul tempo: 0,44 contro 2,87 ms | Supportata per il codice e il caso temporizzato | DLT propria in Python molto costosa; non è una legge generale sul warm start. Storici tempi assoluti non ricostruibili esattamente. |
| 3. Frontale fisso circa 6,1 iterazioni e nessun fallimento | Supportata | Zero fallimenti registrati su entrambi i subset e velocità; non è un limite superiore alla probabilità vera di fallimento. |
| 4. Sei punti DLT fallisce 1,5%, circa 10 iterazioni | Supportata | A 60°/s, 1,45% e 10,045 contro warm 5,0025 iterazioni; una traiettoria riprodotta esattamente. |
| 5. Dopo gap, warm 7,0 contro 5,0 e mai fallisce | Supportata nel campione | 6,95 contro 5,0435 a 200°/s; zero fallimenti dopo i gap nei record. Non è una prova con errori di tracking accumulati. |
| 6. Warm con fallback frontale senza precedente | Raccomandazione ragionevole, pipeline non provata | Il ramo effettivo tenta DLT prima del frontale: distinguere proposta e implementazione misurata. |

| A7 | Esito | Riscontro |
|---|---|---|
| 1. Covarianza migliore globale, AUC 0,965; calibrazione 0,98 | AUC supportata; calibrazione sovrastimata come proprietà generale | U di SciPy conferma 0,964953; il rapporto aggregato 0,98 non corregge la trasformazione angolare né dimostra calibrazione per posa o per errore di modello. |
| 2. Con outlier è più debole, AUC 0,731 | Supportata; spiegazione da precisare | Il modello gaussiano locale è inadeguato; la non indipendenza non è l'unica possibile causa, e outlier indipendenti possono già invalidare quella formula. |
| 3. κ quasi casuale globale, vede geometria non rumore | Supportata per questo miscuglio | AUC 0,5450/0,5384. Il J alla soluzione può risentire indirettamente del rumore via posa stimata; «non vede» è una spiegazione semplificata. |
| 4. A rumore fisso κ funziona, raw/scaled si alternano | Supportata descrittivamente | 0,9713/0,9334 a 2 px; 0,7575/0,7754 a 4 px. Solo nove positivi a 2 px e intervalli sovrapposti: nessuna vittoria statistica generale. |
| 5. Occhio quasi casuale; soglie 30/27 e 100/29% | Supportata nel campione, con arrotondamento | Covarianza: 2936 cattive pose segnalate su 2937, **una mancata**, 995 buone scartate su 3463. Quindi 99,966%, mostrato come 100,0%; non una sensibilità esattamente perfetta. Occhio: 882/2937 e 943/3463. Non valuta il criterio di gaze reale di Sigillum né garantisce sensibilità futura. |
| 6. Yaw non degrada κ con tutti i punti; punti nascosti sì | Supportata per quelle mediane | Circa 4,0→2,9 contro 7,5 con visibilità. «Non degrada il problema» va limitato all'indicatore e al modello ideale, non a ogni errore reale. |
| 7. Potenze inverse: mediana 41 e ancora 6 volte più rapide | 41 supportato; confronto di velocità sovrastimato | 41 iterazioni nel CSV. Il fattore 6 è di una matrice facile da 9 iterazioni; 100 casi danno 1,36 nelle mie misure. Nessuna garanzia di accuratezza `1e-8`. |
| 8. Gershgorin positivo nello 0%, qui non aiuta | Supportata | Nessun limite inferiore positivo nei CSV; resta valido come inclusione spettrale, non è una prova di indefinitezza. |
| 9. Scegliere angolo di covarianza e soglia in gradi | Sovrastimata come decisione operativa già validata | Prima trasformare la covarianza, poi calibrare su errori di modello, camera e inizializzazioni; il controesempio di forma del volto mostra ciò che il punteggio non copre. |

**A1, senza `report.json`.** Le quattro affermazioni numeriche del diario sono supportate: pendenze ricalcolate `0,999988` e `2,000005`; minimi mediani `3,508249e-8` a h=`5,623413e-8` e `6,543275e-11` a h=`1e-5`. La concordanza di rotazione e proiezione con OpenCV è verificata dai test; la derivata è verificata anche dal mio riferimento indipendente. L'ordine di grandezza del passo ottimo è coerente con il bilanciamento errore di troncamento/arrotondamento; il valore esatto dipende da scala e derivate, quindi non va imposto uguale a una potenza di eps senza costanti.

Nessuna delle 45 voci è interamente smentita nei suoi dati numerici principali. Sono errate la promessa implicita di arresto spettrale come accuratezza garantita e l'identificazione esatta fra covarianza di Rodrigues e angolo; sono sovrastimate le estensioni operative e la rappresentatività temporale indicate sopra. Non confondo questi errori con una falsificazione dei CSV.

## Test e prove di rottura

Comando di base, nella copia: `MPLCONFIGDIR=/tmp/nm-audit.F1TuSs/mpl .venv/bin/python -m pytest -q`. Esito: **98 passed**, un avviso di deprecazione di Starlette non pertinente ai metodi numerici. Tutte le mutazioni seguenti sono isolate in `/tmp/nm-audit.F1TuSs/mutant`, ripristinate dopo ciascuna prova; il codice consegnato non è stato corretto o alterato.

| Modifica intenzionale | Esito | Che cosa dimostra |
|---|---|---|
| FR sostituito con GD (`β=0`) | **98 test passano** | I test non identificano la ricorrenza FR. |
| Covarianza angolare moltiplicata per 1,1 | **98 test passano** | Una simulazione a una sola posa e con banda ±20% non rileva questa distorsione. |
| Segno globale del Jacobiano invertito | **8 test del Jacobiano falliscono** | La verifica per differenze centrali protegge davvero il segno. |
| AUC: rango massimo invece del rango medio nei pareggi | **Il test AUC fallisce**, risultato 1,25 invece di 0,5 | Il caso di pareggi è protetto anche senza una libreria esterna. |

Comando ripetibile per le quattro prove: `cd /tmp/nm-audit.F1TuSs/repo && .venv/bin/python /tmp/nm-audit.F1TuSs/mutate.py`.

Altri limiti dei test letti: ADAM può superare il test senza rumore con errore fino a 1° e senza verificare lo stato di arresto; OpenCV viene avviato dalla verità mentre il solver testato parte perturbato, utile per controllare il minimo locale ma non un confronto equo dei bacini; le formule FR/PR/ADAM, il fallback Wolfe e lo stato fallito di IRLS non hanno un test dedicato. I test QR/SVD, Cholesky e AUC, invece, contengono confronti di ricostruzione o riferimenti esterni reali: non sono tutti circolari. I test del generatore che usano la stessa proiezione per costruire e verificare i dati potrebbero condividere un errore, ma il confronto OpenCV e quello SciPy separati riducono quel rischio.

## Integrità, diario e possibilità di riproduzione

Il diario corrisponde sostanzialmente ai numeri salvati e registra anche previsioni smentite: guadagno Hartley non uniforme, famiglia teleobiettivo non degenere nella norma scalata, LM/ADAM/bacini diversi dalle attese, minore successo di IRLS sui gruppi e lentezza delle potenze inverse. È positivo che la previsione A2 scritta dopo i risultati sia dichiarata tale (`predicted_in_advance=False`) e che le soglie dei controlli A2/A3 siano riconosciute come scelte dopo i dati. Non ho trovato evidenze di dati fabbricati o fallimenti eliminati dal conteggio.

Controllo finale di integrità del lavoro di revisione: **101 file preesistenti** confrontati byte per byte con la copia iniziale, esclusi cache/ambienti, **nessuna differenza**. L'unico file aggiunto qui è `REVIEW.md`.

Ci sono differenze minori nei tempi del diario A6: 0,46/2,94 ms contro 0,44/2,87 ms nel report. Le letture possono provenire da esecuzioni diverse, ma non è dimostrabile: senza artefatti versionati vanno allineate o accompagnate dall'identificativo della corsa. Non è evidenza di manipolazione e non cambia il risultato qualitativo.

Tutti i report hanno data 25 novembre 2026; i semi con cifre simili a date future sono soltanto interi, non date di esecuzione. `report.save` usa la data del giorno e copia i flag forniti dal chiamante: `valid=True` prova soltanto che quelle condizioni booleane erano vere, non che ogni clausola del testo sia dimostrata. Per esempio il controllo del primo verdetto A7 accetta un rapporto aggregato vicino a uno e non controlla la trasformazione SO(3). In A7 la tabella salva già il percentile dell'errore spettrale: il difetto non è occultato nei dati, ma il suo significato non è discusso nel verdetto.

**L'ordine degli eventi non si può provare.** Nella cartella esaminata non c'è una storia Git dei passi. Le formule «prima di qualunque codice» del diario e i flag di previsione restano dichiarazioni dell'autore. Per una futura consegna: conservare input, parametri, versioni, log e risultati grezzi della stessa corsa, inclusi tuning, ablation del damping e tempi seriali. Alcune quantità esistono solo nel report aggregato; ho potuto rieseguire, per esempio, l'ablation LM e il fattore 3,8 di A3, ma non ricostruire il tempo storico esatto.

Ho rispettato il divieto di accedere a `../adaptive-visual-privacy`. Le affermazioni sulle 97 sessioni, sui tre soggetti, sugli intervalli misurati e sul vero uso della soglia occhio in Sigillum non sono state verificate alla fonte privata: sono limiti espliciti della revisione, non fatti confermati indipendentemente. La critica alla covarianza e le simulazioni riportate non ne dipendono.

## Cosa non ho controllato

- Non ho rieseguito integralmente tutti gli sweep A1–A7: ho ricalcolato gli aggregati dei CSV, eseguito campioni mirati e confronti indipendenti. In particolare non ho rigenerato le 9.600 esecuzioni del bacino A4, tutti i 6.400 casi A7 o tutti i frame A6.
- Non ho verificato manualmente grafici, rendering 3D e interazioni dell'interfaccia. Le API esercitate dai test passano; questo non certifica la correttezza visiva o ogni parametro dell'app.
- Non ho potuto controllare A8, registrazioni reali, BIWI, errori di calibrazione, distorsione ottica, modelli facciali di altre persone o impatto reale di espressioni e occlusioni. La deformazione controllata del volto è solo una prova di sensibilità.
- Non ho verificato in modo esaustivo tutti gli autovalori dello sweep contro LAPACK: ho ricalcolato gli errori salvati e riprodotto tre casi difficili con `eigvalsh`. I test esistenti coprono altre 20 matrici SPD casuali.
- Non ho dimostrato un minimo globale del PnP, una probabilità futura di successo del tracking o l'ordine asintotico esatto di ogni variante. Le percentuali e gli ordini pubblicati sono statistiche di campioni finiti.
- Non ho variato sistematicamente tutti i parametri: focale, distanza, numero di landmark, pavimento della scala IRLS, budget e tasso ADAM, ampiezza/tipo dei gap e spostamenti degli outlier. Ho usato le variazioni elencate, non una certificazione di robustezza completa.
- Non ho misurato un'efficienza statistica del 95% dei fit robusti, né intervalli di confidenza per tutte le differenze di mediana. Non risultano dimostrate dal materiale.
- Non ho ricostruito l'ordine storico dei lavori e non ho modificato i difetti trovati: l'incarico era una revisione, con scrittura del solo `REVIEW.md` nella cartella originale.

## Le cinque domande più probabili del professore

1. **Che cosa misura davvero l'«angolo di covarianza»?** Deriva la covarianza dal modello linearizzato, mostra perché serve `Jr Cωω Jrᵀ` per l'angolo e spiega perché non misura un errore sistematico del modello del volto.
2. **Come sai che le potenze inverse hanno trovato il minimo autovalore?** Spiega il ruolo del gap e della componente iniziale, presenta il caso che si ferma sul secondo autovalore e distingui tolleranza sulla variazione, residuo e accuratezza reale. Difendi un confronto temporale a pari accuratezza.
3. **Il confronto A4 è equo e stai davvero usando strong Wolfe e FR/PR+?** Scrivi le disuguaglianze e le ricorrenze, spiega scala, riavvii e tuning ADAM, il ripiego che viola Wolfe e perché 12/214 valutazioni non equivalgono direttamente a un rapporto di tempi.
4. **Perché GN è quadratico soltanto in certe condizioni e perché LM dà 1,15?** Distingui Hessiano esatto e approssimato, residuo nullo/non nullo, damping e stima su poche terne; evita di trasformare l'ordine osservato in un teorema del metodo.
5. **Quale perdita robusta minimizzi e che cosa significa «convergenza»?** Specifica peso per landmark bidimensionale, scala ristimata, costante e inizializzazione; confronta lo stesso obiettivo con SciPy e spiega il falso successo IRLS e il peggioramento con outlier raggruppati.

## Traccia dei comandi e riferimenti esterni

Gli script sono esterni alla cartella consegnata, come richiesto. Restano disponibili nell'ambiente attuale:

```text
/tmp/nm-audit.F1TuSs/audit.py        # riferimenti SciPy, Wolfe, covarianza, AUC, Huber, LS
/tmp/nm-audit.F1TuSs/followup.py     # aggregati, riproduzioni, sensibilità e tempi
/tmp/nm-audit.F1TuSs/mutate.py       # quattro mutazioni in un'ulteriore copia
```

Esecuzioni principali, dalla copia `/tmp/nm-audit.F1TuSs/repo`:

```sh
UV_CACHE_DIR=/tmp/nm-audit.F1TuSs/uv-cache uv venv --python 3.11 .venv
UV_CACHE_DIR=/tmp/nm-audit.F1TuSs/uv-cache uv pip install --python .venv/bin/python -r requirements.lock.txt
MPLCONFIGDIR=/tmp/nm-audit.F1TuSs/mpl .venv/bin/python -m pytest -q
.venv/bin/python /tmp/nm-audit.F1TuSs/audit.py
.venv/bin/python /tmp/nm-audit.F1TuSs/followup.py ip stats a2_a1 sensitivity remaining timing
.venv/bin/python /tmp/nm-audit.F1TuSs/mutate.py
```

I log sono `pytest-baseline.txt`, `audit.txt`, `followup.txt`, `remaining.txt`, `timing.txt`, `mutations.txt` e `a3-scale.txt` nello stesso percorso temporaneo. Non sono nuovi file del repository originale. Gli input geometrici e i generatori sono condivisi quando occorre confrontare esattamente lo stesso caso; le proiezioni, derivate numeriche e ottimizzazioni di riferimento dei confronti SciPy non chiamano `nmproj`. Per l'AUC il riferimento usa soltanto le colonne dei CSV e SciPy. La DLT indipendente costruisce da sé A e le trasformazioni, con SVD LAPACK.

Ho consultato solo fonti primarie per il comportamento delle librerie: la [documentazione SciPy di `least_squares`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) definisce la perdita componente per componente, ragione per usare qui le norme dei residui per landmark nel confronto Huber; la [documentazione SciPy di `line_search`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html) distingue un passo strong Wolfe dal fallimento della ricerca. Le ricorrenze ADAM sono confrontate con il [lavoro originale di Kingma e Ba](https://arxiv.org/abs/1412.6980). Le derivate, l'analisi GN/LM e la trasformazione della covarianza qui sopra sono ricavate nella revisione, non dedotte dai verdetti.

