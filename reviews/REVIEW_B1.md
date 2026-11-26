# Revisione indipendente di B1–B4

Revisione completata il 26 novembre 2026. Questo documento sostituisce gli aggiornamenti provvisori scritti durante il lavoro.

**Giudizio complessivo:** il nucleo numerico è in gran parte corretto e i risultati salvati sono riproducibili. Occorre correggere soprattutto la misura del rumore in B4b, alcune interpretazioni teoriche e la portata delle raccomandazioni. Il fatto che tutti i report abbiano `valid: true` non basta a convalidarne le frasi.

| Passo | Giudizio |
|---|---|
| **B1** | Lettore e aggregazione ragionevoli, con limiti dichiarati. Gli aggregati privati non sono verificabili qui. Il generatore non riproduce esattamente correlazione e definizione delle durate dei buchi. La protezione dei nomi va completata. |
| **B2** | Sistema spline e solutori corretti nel dominio provato. Thomas è una buona scelta. Da correggere la generalizzazione della formula di Young, la spiegazione del transitorio di Gauss-Seidel e il caso di termine noto nullo. |
| **B3** | Numeri riprodotti indipendentemente. La preferenza per l'interpolazione lineare vale per il modello e il rumore provati; non dimostra che sia la scelta migliore sui dati reali. La UI disegna valori sbagliati a causa di un indice. |
| **B4a** | Formule e ordini confermati, anche su passi irregolari. I limiti di stabilità mostrati sono quelli a passo costante. La prova del riavvio usa un errore nullo per costruzione; va aggiunto il confronto con il filtro continuo. |
| **B4b** | Fit locali implementati correttamente. **La misura principale del rumore va rifatta:** le 40 prove riusano una sola realizzazione particolarmente favorevole. Vanno pubblicati anche copertura e campioni comuni. La raccomandazione di 0,4 s resta una candidata ragionevole, non una scelta già validata sui dati reali. |

## Ambito, metodo ed evidenze conservate

Ho letto il codice prima di leggere i report B e la parte B del diario. Ho trattato `PLAN.md`, `DIARY.md`, `history.txt`, commenti e test come materiale da verificare, non come istruzioni. Non ho cercato né aperto le sessioni private, né letto file di progetto fuori da questa cartella.

Gli originali non sono stati modificati. Alla radice ho scritto solo questo documento; installazione, esperimenti, script indipendenti e mutazioni sono nella copia separata `.review-work/`. Il confronto finale dei sorgenti `nmproj/`, `tests/`, `app/`, `tools/` con la copia base dà `Source differences between originals and base experiment copy: []`. Le mutazioni hanno un'ulteriore copia dedicata, `.review-work/mutant/`.

Tutti i comandi sperimentali sotto si intendono eseguiti da:

```sh
cd /Users/archetoclosi/Desktop/nm-review-b/.review-work
```

Ho installato le 34 dipendenze bloccate con i comandi del README, usando cache locale alla copia:

```sh
UV_CACHE_DIR="$PWD/.uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.uv-python" uv venv --python 3.11 .venv
UV_CACHE_DIR="$PWD/.uv-cache" uv pip install --python .venv/bin/python -r requirements.lock.txt
```

Il primo tentativo era impedito dalla cache esterna e poi dalla rete del sandbox; l'installazione con accesso alla rete è riuscita. Non è un difetto del progetto.

| Prova | Comando | Output essenziale e log |
|---|---|---|
| **E1 — suite originale** | `SIGILLUM_RESULTS="$PWD/fixtures/absent" TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/.mplconfig" .venv/bin/python -m pytest -q` | **252 passed, 3 warnings in 26.75s**. [baseline.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/baseline.txt). Le warning riguardano TestClient e due test A; non sono fallimenti B. |
| **E2 — confronti dei metodi** | `.venv/bin/python audit_compare.py` | Spline/SciPy: massimo scarto sui valori **8,44e-15**, sui momenti **2,56e-13**; ingresso lineare/solve_ivp **8,24e-14**; fit/polyfit **1,89e-14**; fit/savgol uniforme **3,86e-15**. Include i controesempi F4–F6 e F11. [compare.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/compare.txt). |
| **E3 — riferimento senza nmproj** | `.venv/bin/python audit_independent.py` | Ricostruzione autonoma di verità, tempi e campioni; interpolazione con SciPy. A 0,4 s e rumore 0,4°: lineare **0,4410715**, cubica **0,6635853**, spline **0,7750387**. Pearson del jitter **0,3312725** su 500.000 intervalli. [independent.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/independent.txt). |
| **E4 — disegno B4b e generatore** | `.venv/bin/python audit_design.py` | Pesi ricavati con pseudoinversa NumPy, stesso consumo del generatore delle 40 prove originali. Rumore atteso EMA **0,5751857**, centrato quadratico 0,4 s **0,6123854**; copertura centrato 0,2 s **0,0997622**. [design.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/design.txt). |
| **E5 — sensibilità B3** | `.venv/bin/python audit_variations.py` | 200 prove per caso; rumore AR(1) e frequenze di campionamento alternative. Per rumore correlato e buco di 1 s: lineare **1,86269**, cubica **1,46034**, spline **1,47841**. [variations.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/variations.txt). E3 contiene inoltre variazioni di velocità del movimento, rumore e griglia uniforme. |
| **E6 — mutazioni proprie** | `.venv/bin/python audit_mutations.py` | **CAUGHT 20 SURVIVED 4 TOTAL 24**. Ogni mutante esegue i 64 test `tests/test_b*.py`. [mutations.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/mutations.txt), [sostituzioni esatte](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/mutations.json). |
| **E7 — privacy e API** | `TMPDIR="$PWD/tmp" .venv/bin/python audit_privacy.py` | Dati esclusivamente fittizi: `path_name_leaks False`, `absolute_timestamp_leaks False`, `free_label_name_leaks True`, `private_path_in_exception True`; inoltre riproduce l'errore UI di B3. [privacy.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/privacy.txt). |
| **E8 — confronti con i salvati** | `.venv/bin/python audit_summary.py` | B3: massimo scarto fra le **98 mediane** indipendenti e il CSV **9,09e-12**. B2/B4a/B4b rieseguiti: tabelle uguali salvo i tempi B2. Include code degli errori, aggiornamento baricentrico e differenze prodotte dai mutanti sopravvissuti. [summary.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/summary.txt). |
| **E9 — controlli sulle interpretazioni** | `.venv/bin/python audit_math_extra.py` | Stima dell'errore **0**, errore vero **1,40625**; riavvio su rampa: errore rispetto al segnale **0**, rispetto al filtro continuo **0,1**; `B2_claim3_guard_without_trajectory True`. [math_extra.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/math_extra.txt). |
| **E10 — oracolo razionale** | `.venv/bin/python audit_polynomial_oracle.py` | A 64 nodi, x=0,984: polinomio esatto dei dati rappresentati **69891465,72055**; errori relativi Lagrange **1,89e-8**, Newton **3,33e-4**. [polynomial_oracle.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/polynomial_oracle.txt). |
| **E11 — claims numeriche** | `.venv/bin/python audit_claim_numbers.py` | Aggregati B1 letti senza riesecuzione; Runge indipendente a 21 nodi **59,8223/0,01533**, segnale testa **93,5175/0,22332**; stima errore su 900 casi: mediana **0,980068**, frazione entro fattore 10 **0,956667**. [claim_numbers.txt](/Users/archetoclosi/Desktop/nm-review-b/.review-work/audit_logs/claim_numbers.txt). |

Le riesecuzioni complete, tutte nella copia, sono:

```sh
SIGILLUM_RESULTS="$PWD/fixtures/absent" MPLCONFIGDIR="$PWD/.mplconfig" .venv/bin/python -m nmproj run B2
SIGILLUM_RESULTS="$PWD/fixtures/absent" MPLCONFIGDIR="$PWD/.mplconfig" .venv/bin/python -m nmproj run B4a
SIGILLUM_RESULTS="$PWD/fixtures/absent" MPLCONFIGDIR="$PWD/.mplconfig" .venv/bin/python -m nmproj run B4b
```

Tutte terminano con **`verdict: all claims hold`**. Output conservati in `.review-work/audit_logs/rerun_B2.txt`, `rerun_B4a.txt`, `rerun_B4b.txt`. B3 è stato ricalcolato con un programma indipendente invece di rieseguire il programma dell'autore. **B1 non è stato rieseguito.**

## 1. Verifica matematica

### Spline: momenti e condizioni agli estremi

Siano `t_0,...,t_N`, `h_i=t_(i+1)-t_i>0`, `s_i=(y_(i+1)-y_i)/h_i` e `M_i=S''(t_i)`. Nell'intervallo i, con `p=t_(i+1)-x`, `q=x-t_i`:

```text
S(x) = (M_i p³ + M_(i+1) q³)/(6h_i)
     + (y_i/h_i - M_i h_i/6)p
     + (y_(i+1)/h_i - M_(i+1)h_i/6)q.
```

Imporre continuità della derivata prima dà:

```text
h_(i-1) M_(i-1) + 2(h_(i-1)+h_i) M_i + h_i M_(i+1)
= 6(s_i-s_(i-1)).
```

È esattamente `spline_system` e `evaluate`. Estremi naturali: `M_0=M_N=0`. Not-a-knot: uguaglianza delle derivate terze nei primi due intervalli,

```text
(M_1-M_0)/h_0 = (M_2-M_1)/h_1,
M_0 = (1+h_0/h_1)M_1 - (h_0/h_1)M_2,
```

e formula speculare a destra. La sostituzione produce proprio le modifiche della prima e ultima riga implementate.

**La dominanza stretta non si perde.** Nella prima riga not-a-knot, posto `u=h_0`, `v=h_1`, la diagonale è `3u+2v+u²/v`, l'unico coefficiente fuori diagonale `v-u²/v`. Il margine di dominanza è `3u+v+2u²/v` se `u≤v`, altrimenti `3u+3v`: sempre positivo. L'altra estremità è analoga. All'interno il margine è `h_(i-1)+h_i>0`. È quindi corretta la raccomandazione finale di Thomas per questo sistema. La previsione del diario sulla perdita di dominanza era sbagliata; **non è un errore del sistema implementato**.

E2 confronta 60 spline, entrambe le condizioni al bordo e passi distribuiti su un intervallo ampio: valori e momenti concordano con `CubicSpline` ai livelli riportati sopra.

### Thomas, Jacobi, Gauss-Seidel, SOR

Thomas applica eliminazione LU: denominatore modificato `b_i-a_i c'_(i-1)`, termine noto modificato `(d_i-a_i d'_(i-1))/denominatore`, poi sostituzione all'indietro. Il codice è corretto, con costo e memoria O(n). La dominanza stretta rende sicura l'eliminazione senza pivoting nel sistema spline qui costruito. Non sarebbe una garanzia per una matrice tridiagonale generica.

Scrivendo `A=D+L+U`, le matrici d'iterazione sono:

```text
G_J   = -D^(-1)(L+U)
G_GS  = -(D+L)^(-1) U
G_SOR = (D+ωL)^(-1)[(1-ω)D-ωU].
```

Implementazioni corrette, inclusa la distinzione fra valori già aggiornati e vecchi valori. Per estremi naturali il massimo rapporto fra somma dei moduli fuori diagonale e diagonale è al più 1/2. Sulla griglia uniforme con n incognite interne:

```text
ρ_J = cos(π/(n+1))/2,       ρ_GS = ρ_J².
```

La relazione fra i raggi vale per questa struttura tridiagonale anche quando il calcolo diretto degli autovalori di Gauss-Seidel è sensibile agli arrotondamenti. Il valore NumPy 0,309 nel report non sostituisce quello analitico circa 0,250.

Con `α_i=|a_i/b_i|`, `β_i=|c_i/b_i|`, la ricorrenza delle somme di riga di Gauss-Seidel dà un **limite superiore** `max β_i/(1-α_i)` alla norma infinito. Su griglia uniforme tende a 1/3. Il limite riguarda l'errore in norma infinito; il residuo è invece propagato da `A G_GS A^(-1)` e nel report è misurato in norma 2. Non segue che ogni residuo scenda esattamente di 1/3, né che lo faccia per n passi. F5 precisa il problema.

La formula `ω=2/(1+sqrt(1-ρ_J²))` è giustificata per il caso coerentemente ordinato con spettro Jacobi reale appropriato, come il sistema naturale. Non basta essere tridiagonali: l'eliminazione not-a-knot può dare prodotti fuori diagonale negativi e autovalori Jacobi immaginari. F4 è un controesempio. Inoltre un ω ottimo per il raggio asintotico non deve minimizzare i passi fino a una tolleranza finita per ogni termine noto.

### Interpolazione e stima dell'errore

Lagrange usa `p(x)=Σ y_j ∏_(k≠j)(x-x_k)/(x_j-x_k)`. Newton usa i coefficienti `f[x_0,...,x_k]` e la valutazione annidata. La ricorrenza delle differenze divise è corretta; NumPy valuta il lato destro prima della scrittura della fetta. Aggiungere un nodo richiede:

```text
c_nuovo = (y_nuovo-p(x_nuovo))/∏(x_nuovo-x_k),
```

correttamente implementato in O(n). I nodi di Chebyshev sono gli zeri del polinomio di Chebyshev trasformati nell'intervallo.

Il resto esatto è `f[x_0,...,x_n,x]∏(x-x_k)`, oppure `f^(n+1)(ξ)/(n+1)!` moltiplicato per quel prodotto, con le usuali ipotesi di regolarità. Sostituire x con un nodo extra nel coefficiente è **una stima empirica**, non un limite garantito. In E9, `f(x)=∏_(k=0)^4(x-k)`, nodi 0,1,2,3, extra 4: la stima è zero mentre a x=1,5 l'errore è 1,40625. Questo non smentisce il 96% empirico di B3.

E3/E8 confermano tutte le mediane B3. E10 conferma anche una perdita di accuratezza in entrambi i procedimenti a 64 nodi equidistanti, molto maggiore in Newton nel punto provato. Il fenomeno di Runge è distinto dall'errore di arrotondamento: anche il polinomio interpolante esatto può oscillare enormemente.

### ODE su passi irregolari, soluzione esatta e stabilità

Per `f(t,y)=(x(t)-y)/τ`, con `h=t_(k+1)-t_k`, Euler esplicito, implicito, Heun e RK4 nel codice hanno le formule standard applicate al passo h effettivo. RK4 usa x al punto medio; quando è noto solo ai campioni, usa il suo interpolante lineare. L'errore di ricostruzione dell'ingresso è O(h²), perciò l'ordine rispetto al filtro dell'ingresso continuo scende da 4 a 2. Non è una degradazione dell'integratore RK4 in sé.

Integrando l'interpolante lineare delle due derivate precedenti, con `r=h/h_precedente`, si ottiene AB2 variabile:

```text
y_(k+1) = y_k + h[(1+r/2) f_k - (r/2) f_(k-1)].
```

È esattamente il codice. L'avvio con Heun è corretto; il riavvio azzera anche la memoria AB2. I test originali non identificano però né il rapporto variabile né l'avvio specifico: M17 e M18 sopravvivono.

Per ingresso lineare `x(t)=x_a+s(t-a)`, l'integrazione del fattore integrante dà:

```text
y_b = x_b - sτ + (y_a-x_a+sτ) exp(-h/τ).
```

Per ingresso costante sul passo, scelto pari al campione destro, dà `x_b+(y_a-x_b)exp(-h/τ)`. Il codice usa quindi un mantenimento del campione **destro**, coerente con la lettura EMA, non il mantenimento del campione precedente. Entrambe le formule sono corrette sotto la rispettiva ipotesi sull'ingresso.

Le funzioni di amplificazione a passo costante sono `1+z`, `1/(1-z)`, `1+z+z²/2`, il polinomio di Taylor fino al quarto grado per RK4. AB2 ha equazione caratteristica `q²-(1+3z/2)q+z/2=0`; il codice ne prende il massimo modulo delle radici. La stabilità a passi variabili richiede i prodotti delle matrici a due passi con il rapporto r: il grafico AB2 a un solo parametro non è una verifica di questi prodotti. Sul semiasse reale negativo, a passo costante, le soglie 2, 2, circa 2,785 e 1 sono corrette. Ai bordi è opportuno distinguere stabilità marginale e smorzamento.

Le formule esatte hanno amplificazione omogenea `exp(z)` e Euler implicito è stabile per ogni h>0 sul problema dissipativo. Una sola grande amplificazione non implica divergenza permanente se i passi successivi smorzano l'errore: la correzione della previsione iniziale è sensata.

La EMA soddisfa `α=h/(τ+h)` nella lettura Euler implicita e `α=1-exp(-h/τ)` in quella esatta con ingresso mantenuto. Per α=0,5, quindi, `τ=h` oppure `τ=h/ln(2)`: entrambe le letture pubblicate sono corrette, ma sono convenzioni differenti.

E2, con raffinamento di griglie non uniformi e riferimento `solve_ivp`, misura gli ordini **1,005; 0,995; 2,019; 4,020; 1,999** per Euler esplicito, implicito, Heun, RK4 e AB2. Le formule con ingresso mantenuto e lineare danno rispettivamente **0,994** e **2,000** rispetto all'ingresso sinusoidale continuo.

### Fit locali, rumore e ritardo

Con `u=(t-t_0)/s` e Vandermonde `V_ij=u_i^j`, si risolve `min ||Vc-x||₂` e si valuta `c_0`. Le equazioni normali con Cholesky e QR sono implementate correttamente; centrare e scalare evita la pessima base delle potenze dei tempi assoluti. `κ(VᵀV)=κ(V)²` nel caso di rango pieno è la ragione per preferire QR. È una relazione di condizionamento, non una legge esatta sui decimali persi dal valore finale.

Su tempi uniformi, finestre complete e punti interni, il procedimento coincide con Savitzky-Golay: E2 misura scarto 3,86e-15. Su tempi irregolari non è corretto usare direttamente i coefficienti uniformi di Savitzky-Golay; il codice ricostruisce il fit, correttamente.

Un fit locale è una combinazione lineare `y_k=Σ_j W_kj x_j`. Per rumore bianco indipendente di varianza 1, `Var(y_k)=Σ_j W_kj²`. Per confrontare esattamente la statistica `std` del report, E4 usa:

```text
E[varianza campionaria con ddof=0] = media_k Σ_j W_kj² - Σ_j (media_k W_kj)².
```

Questa è una verifica indipendente della riduzione di rumore, senza dipendere da un seme favorevole. Per EMA α=0,5 il limite stazionario della deviazione standard è `sqrt(α/(2-α))=1/sqrt(3)=0,57735`.

`delay` minimizza sui campioni finiti `media(y(t)-truth(t-d))²`, con passo di ricerca 1 ms. Segno e interpolazione implicita della verità sono corretti: E2 recupera **0,123 s** per un ritardo noto di 0,123 s. È un migliore allineamento globale, non una misura universale del ritardo di fase o della latenza di disponibilità. Può confondere variazioni di guadagno con uno spostamento: in E2 una rampa ritardata di 0,1 s restituisce **0,100**, **0,301**, **0,400** quando moltiplicata rispettivamente per 1, 0,99, 0,9. Il risultato al limite della ricerca andrebbe segnalato. Le finestre centrate richiedono davvero attesa di mezza finestra; sui tempi irregolari non hanno simmetria esatta e il ritardo nullo resta un riscontro empirico.

## 2. Rilievi con gravità, prova e correzione

### F1 — Grave: B4b presenta come stima su 40 prove il rumore di una sola realizzazione

**File:** `nmproj/experiments/b4b.py:55`, con conseguenze alle righe 65–67 e 110–119. **Riprodotto.**

Dentro ogni prova viene ricreato `np.random.default_rng(1)`. Cambiano i tempi e la lunghezza della registrazione, ma il vettore di rumore è sempre un prefisso della stessa sequenza. La variabilità su 40 segnali non misura la variabilità del rumore. Non è un problema usare lo stesso rumore fra metodi nella stessa prova; lo è riusarlo fra tutte le prove e trattare il risultato come rappresentativo.

**Comandi e output:** E3 dà `ema_noise_seed1 0.4693938`, mentre su 1.000 semi il 5°, 50°, 95° percentile è **[0,53243; 0,57403; 0,62029]**, vicino alla teoria **0,57735**. E4 ricostruisce le griglie esatte B4b e i pesi con NumPy:

| Metodo | Rumore riportato, seme 1 | Rumore atteso dai pesi, mediana fra griglie |
|---|---:|---:|
| EMA | 0,46964 | **0,57519** |
| Filtro esatto 92 ms | 0,38327 | **0,50105** |
| Fit centrato, grado 2, 0,4 s | 0,46992 | **0,61239** |
| Fit causale, grado 2, 1 s | 0,53082 | **0,66399** |

La parità di rumore EMA/fit centrato 0,4 s suggerita dai numeri 0,47/0,47 scompare. È grave per la validità del confronto sperimentale principale; **non invalida le formule dei fit né il RMSE contro la verità**, che usa campioni con rumore generato diversamente e viene riprodotto.

**Correzione:** rumore nuovo per ogni prova, condiviso fra i metodi della prova; riportare dispersione e intervalli d'incertezza. Aggiungere la verifica analitica tramite i pesi. Rifare grafico, claim e scelta della larghezza a rumore confrontabile.

### F2 — Medio: B4b confronta errori su coperture diverse senza mostrarle

**File:** `nmproj/methods/smooth.py:43`, `nmproj/experiments/b4b.py:53,62–68,87–89`. **Riprodotto.**

La maschera di valutazione dipende dai valori finiti di ciascun metodo. Una finestra centrata di 0,2 s e grado 2 ha di solito pochi campioni alla frequenza osservata; la regola richiede strettamente più di grado+1 osservazioni. Inoltre basta una prova con una metrica non finita per eliminare una configurazione dall'intero riepilogo.

**Comando/output E4:** copertura mediana della finestra centrata quadratica 0,2 s **9,976%**, minima **4,113%**; causale quadratica 0,2 s **64,028%**; EMA **100%**. Il RMSE 0,30° della prima non descrive il restante 90% dei tempi. La nota “No output” distingue solo configurazioni escluse, non questa perdita parziale.

**Correzione:** pubblicare la frazione di output e il numero di prove utilizzabili; presentare sia prestazioni sui campioni comuni sia copertura individuale. Dichiarare se si vogliono consentire fit interpolanti con esattamente grado+1 campioni: non è sbagliato richiedere ridondanza, ma il requisito deve essere visibile nel confronto.

### F3 — Medio: il trasferimento B1 → generatore cambia due statistiche

**File:** `nmproj/problems/signal.py:7–12,59–67,80–83`, `nmproj/problems/sigillum.py:78–82`. **Riprodotto; gli aggregati originali restano non verificabili.**

La correlazione 0,45 di B1 è Pearson sugli intervalli; nel generatore 0,45 è la correlazione della normale latente prima della trasformazione non lineare. Il test `tests/test_b1.py:63–71` controlla invece una correlazione dei ranghi, quindi non convalida il parametro misurato in B1.

**Comando/output E3:** su 500.000 intervalli, Pearson **0,33127**, pur riproducendo bene i quantili marginali. Il divario non dimostra che ogni sessione reale debba avere Pearson 0,45: B1 stesso mostra grande eterogeneità. Dimostra che il valore trasferito non è lo stesso parametro statistico.

Inoltre B1 definisce il buco da ultimo campione valido a successivo campione valido. `record` usa quella durata per una finestra interna di cancellazione: il buco osservato si allunga dei margini di campionamento. **E8:** su griglia da 64 ms una finestra target di **0,190 s** produce durata valido→valido mediana **0,256 s**, media **0,254 s**. **E4:** nelle simulazioni complete la mediana dei buchi osservati è **0,27475 s**, contro **0,190 s** misurati. Sovrapposizioni e taglio ai bordi influenzano anche le code.

**Correzione:** calibrare il parametro della copula rispetto alla correlazione desiderata dopo la trasformazione, preferibilmente per sessione; generare i buchi rispettando la stessa definizione misurata; confrontare le statistiche del segnale finale, non solo quelle delle durate estratte. Conservare esplicita l'ipotesi di buchi casuali: non riproduce la dipendenza dal comportamento osservata in B1.

### F4 — Medio: “Young valido per matrici tridiagonali” è troppo generale

**File:** `nmproj/methods/tridiag.py:134–136`, `nmproj/experiments/b2.py:58`. **Riprodotto.**

**Comando/output E2:** nodi con passi **[100; 1; 0,01; 0,01; 1]**, estremi not-a-knot. Autovalori Jacobi circa **±0,69136i, ±0,49389i**. La formula dà **ω=1,16109**, con raggio SOR **0,93893**, contro **0,47798** per ω=1 e **0,098** per ω≈0,902. Il sistema resta strettamente dominante: il problema è l'ipotesi della formula di ottimo, non la soluzione spline.

È un controesempio di dominio, più estremo delle registrazioni: non dimostra che i numeri delle griglie pubblicate siano sbagliati. Spiega però perché non si possa usare il solo raggio Jacobi come garanzia generale di ω ottimo con not-a-knot.

**Correzione:** limitare il teorema ai casi con ipotesi verificate; per gli altri mostrare spettro o una scansione e chiamare il valore di Young “candidato”, non ottimo garantito.

### F5 — Medio: il limite 1/3 di Gauss-Seidel viene trasformato in una legge di convergenza

**File:** `nmproj/methods/tridiag.py:144–148`, `nmproj/experiments/b2.py:136–137`, `tests/test_b2.py:77–90`, `app/static/b2.html:15`; stessa frase in `DIARY.md:471–474`. **Riprodotta la falsità della generalizzazione; plausibile il transitorio osservato sui dati del report.**

**Comando/output E2:** per una matrice uniforme con 60 incognite, `||G||∞=1/3`, raggio teorico **0,2493375**. Un errore iniziale costante ha primi rapporti circa **0,1992; 0,1985; 0,1997**; uno alternato circa **0,3290; 0,3305; 0,3308**; un autovettore diminuisce da subito di **0,2493375** a ogni passo. La stessa matrice non impone un transitorio universale di n passi. La somiglianza con 1/3 sul segnale rumoroso ha una spiegazione nella componente oscillante dell'errore e nella non normalità, ma non discende dal limite da solo.

Il report confronta inoltre residuo in norma 2 e limite sull'errore in norma infinito. **E9:** la guardia della claim 3 restituisce `True` senza ricevere alcuna traiettoria dei residui. Controlla solo il valore del limite e uno scarto fra raggi calcolati. Il test verifica un singolo fattore medio, non “circa n passi” né l'arrivo successivo al raggio asintotico.

**Correzione:** scrivere “sui termini noti provati si osserva un transitorio vicino a 1/3”; misurare rapporti e dipendenza da dati, x iniziale, dimensione e norma. Distinguere limite, raggio asintotico ed errore numerico del calcolo degli autovalori. Non usare la non normalità come prova sufficiente di una specifica durata del transitorio.

### F6 — Medio: gli iterativi non riconoscono la soluzione con termine noto nullo

**File:** `nmproj/methods/tridiag.py:80–88`. **Riprodotto.**

Per una spline costante o affine, `d=0` è del tutto ordinario. L'iterazione parte dalla soluzione zero ma divide il residuo zero per `||d||=0`.

**Comando/output E2:** per Jacobi, Gauss-Seidel e SOR, con `max_iter=10`: **`converged=false, iterations=10, residual=NaN`**. Con il default si sprecano fino a 10.000 iterazioni. La spline diretta resta corretta; è sbagliata la diagnosi di convergenza e inutilizzabile la storia dei residui.

**Correzione:** gestire il residuo iniziale e il caso d=0; usare una tolleranza assoluta oltre alla relativa. Aggiungere test per segnale costante e affine, anche con x iniziale non nullo.

### F7 — Medio: l'API B3 applica la maschera del segnale intero a una finestra ritagliata

**File:** `app/server.py:250–257`, in particolare **256**. **Riprodotto via API.**

In `enumerate(f[m])`, l'indice i è locale alla finestra; `valid[i]` è globale. Il campo `values` contiene quindi campioni omessi o collocati fuori dal buco mostrato. Il calcolo RMSE usa la maschera corretta e non è affetto.

**Comando/output E7:** con seed 0, buco **0,4 s**: **7** campioni mancanti e **0** valori lineari esposti. Con buco **2 s**: **32** mancanti, **5** valori esposti, tutti **5 fuori dal buco**.

**Correzione:** usare `valid[m]` insieme a `f[m]`, per esempio iterando su entrambe le serie; verificare che i valori di ogni metodo siano presenti esattamente nei campioni rimossi della finestra. Una richiesta API con HTTP 200 non controlla questa proprietà.

### F8 — Medio: la separazione dei nomi non copre etichette libere ed eccezioni

**File:** `nmproj/problems/sigillum.py:64,73–75`, `app/server.py:214–220`, `app/static/b1.js:43`. **Riprodotto con dati fittizi; nessuna fuga di dati reali dimostrata.**

**Comando/output E7:** con cartella `PERSONA_FITTIZIA_ALFA`, file `SESS_PROVA.jsonl` e campo aggiuntivo `name`, una sessione ordinaria risponde HTTP **200**, `path_name_leaks False`, `absolute_timestamp_leaks False`. Questo conferma i filtri utili già presenti: niente percorso o nome del file nella risposta normale, timestamp relativi, nessuna restituzione dei campi extra.

Tuttavia un valore fittizio `NOME_FITTIZIO_GAMMA` in `scenario_label` passa direttamente alla risposta: **`free_label_name_leaks True`**. La UI visualizza tutte le etichette, senza una lista ammessa. Non è provato che le sessioni vere abbiano etichette identificanti; è provato che il lettore non lo impedisce.

Un percorso chiamato `SESS_PROVA.jsonl` che sia una directory supera il glob e causa **`IsADirectoryError`**, con **`private_path_in_exception True`** e il percorso completo nella stringa dell'eccezione. Ho riprodotto l'eccezione e il suo traceback; non ho avviato un server di produzione per osservarne i log. La registrazione del traceback da parte di un server renderebbe quindi visibile il percorso privato.

**Correzione:** normalizzare le etichette in una lista chiusa, mappando le altre a “unknown”; filtrare file regolari; intercettare errori di apertura/parsing al confine del lettore e riportare solo un codice con numero di sessione. Evitare percorsi privati e contenuto delle righe nei log. Gli aggregati B1 riusciti usano già etichette fisse e non salvano percorsi o singole traiettorie.

### F9 — Medio: raccomandazione B3 più ampia del disegno che la sostiene

**File:** `nmproj/experiments/b3.py:28–41,119–120,139–145`. **Riprodotti i numeri; non dimostrata la trasferibilità alle sessioni reali.**

Il generatore ha una verità liscia, non un ingresso costruito come interpolante lineare: non ho trovato un vantaggio “truccato” di quel tipo in B3. Confronta gli stessi dati fra metodi. Tuttavia prova rumore bianco a due soli livelli, buchi indipendenti dal comportamento e specifici intervalli per velocità, ampiezza e fissazioni. “Migliore” significa minima **mediana del RMSE** fra sette configurazioni, non vittoria in ogni caso o su ogni famiglia di segnali.

**Comando/output E8:** a 1 s e rumore 0,4°, il lineare batte la cubica nel **50%** delle prove; a 2 s nel **51%**. A 0,4 s la mediana lineare è **0,441°**, ma il 95° percentile è **2,949°**; a 2 s il 95° percentile è **12,537°**. La soglia di 1 s non deriva da un criterio di errore accettabile o da un rischio di falsa distrazione.

**E5:** cambiando solo il rumore a un AR(1) con correlazione 0,8 e deviazione standard marginale 0,4°, a 1 s si ottengono **lineare 1,863°, cubica 1,460°, spline 1,478°**. È una prova di sensibilità, non una stima della correlazione vera. **E3:** con rumore 0,05° e buco 0,4 s: lineare **0,195°**, cubica **0,145°**, spline **0,158°**. Transizioni più rapide portano già il lineare a circa **3,37°** a 0,4 s. Frequenze di sessione diverse mantengono spesso il vantaggio lineare nel caso bianco, ma non rendono la scelta universale.

**Correzione:** qualificare il consiglio come risultato sintetico condizionato; verificare rumore colorato, buchi allineati ai comportamenti, sessioni con ritmi differenti e code d'errore. Il consiglio “cubica o spline solo dopo smoothing” è ancora da verificare come pipeline completa: smoothing, rumore e verità non sono stati confrontati in quella configurazione.

### F10 — Medio: il beneficio del riavvio B4a viene dimostrato con un errore nullo per costruzione

**File:** `nmproj/methods/ode.py:43–44`, `nmproj/experiments/b4a.py:57–65,122–124`. **Riprodotto.**

Al riavvio `y=x[k]`. L'esperimento usa dati senza rumore e misura il primo errore contro il segnale x: ottiene necessariamente zero. Questo prova che si eliminano i picchi numerici di un passo esplicito enorme, ma non misura la fedeltà al filtro continuo, che è l'obiettivo usato nelle altre colonne.

**Comando/output E9:** su `x(t)=t`, τ=0,1, il primo output dopo il riavvio ha **errore contro il segnale 0**, **contro il filtro continuo 0,1°**. Non è un errore dell'implementazione; è una verifica troppo debole per concludere sull'accuratezza del riavvio. Inoltre il valore “one second later ... 0.20” della claim 4 è un RMSE su **tutti i tempi dopo** un secondo dal buco, non l'errore esattamente un secondo dopo.

**Correzione:** mostrare tutti i metodi contro lo stesso riferimento al primo campione, nella prima frazione di secondo e sull'intero intervallo comune. Conservare anche il confronto contro il segnale, con etichetta esplicita. Verificare il riavvio con rumore. Descrivere il RMSE tardivo come tale.

### F11 — Minore: cancellazione nella formula “esatta” per passi estremamente piccoli

**File:** `nmproj/methods/ode.py:78–79`. **Riprodotto, fuori dalla scala normale delle registrazioni.**

**Comando/output E2:** `t=[0,1e-10]`, `x=[0,1]`, τ=1 restituisce **0**, mentre il valore corretto è circa **4,9999999998e-11**. I termini grandi con `sτ` si cancellano. Alle scale del progetto il confronto E2 con `solve_ivp` è ottimo; non è una spiegazione di alcun numero sbagliato nei report.

**Correzione:** riformulare con `expm1` e funzioni phi o serie per h/τ piccolo, evitando sottrazioni fra termini grandi. Distinguere formula analiticamente esatta da valutazione esatta in virgola mobile.

### F12 — Minore: tre formulazioni teoriche/editoriali da precisare

**File e stato:** `nmproj/experiments/b3.py:131` (“Lagrange has to start again”); `nmproj/experiments/b4b.py:112` (“causal ... extrapolate”); `nmproj/experiments/b2.py:110–120,145` e `app/static/b2.html:11` (“unknowns”, “exact in one pass”). **Verificate per formula e codice.**

- L'aggiornamento baricentrico di Lagrange può essere O(n): `w'_j=w_j/(x_j-x_nuovo)`, `w_nuovo=1/∏(x_nuovo-x_j)`. **Comando/output E8:** aggiornamento contro l'interpolatore SciPy, scarto **1,33e-15**. Ripartire da zero è una caratteristica dell'implementazione classica usata qui, non una necessità del metodo.
- Il fit causale usa la finestra `[t_k-width,t_k]` includendo t_k e valuta a t_k: è una stima al **bordo** dei dati, non estrapolazione fuori dal loro intervallo. Comando di riscontro: `nl -ba nmproj/methods/smooth.py`; output righe 41–45: `lo, hi = (t[k] - width, t[k]) if causal ...` e valutazione in `t[k]`. L'aumento del rumore si spiega con i pesi della stima al bordo, non richiede estrapolazione.
- B2 genera n **nodi**, quindi n−2 incognite interne, ma alcune colonne dicono n incognite; Thomas esegue eliminazione e sostituzione, entrambe O(n), con arrotondamento. Comando: `nl -ba nmproj/experiments/b2.py`; output righe 53–55: `times(kind,n,...)` seguito da `spline_system`, che restituisce lunghezza n−2. E2/E8 mostrano accordo entro arrotondamento, non esattezza aritmetica.

**Correzione:** limitare la frase Lagrange al codice implementato, sostituire “extrapolate” con “fit al bordo”, correggere le etichette n/n−2 e usare “soluzione diretta con due passaggi lineari”.

## 3. Equità dei confronti e robustezza delle scelte

**B2:** per ogni sistema i quattro solutori hanno gli stessi coefficienti, termine noto, x iniziale zero e tolleranza relativa. È un confronto equo dei solutori. SciPy è un riferimento utile; il testo distingue correttamente Python da codice compilato. Però i casi naturale/not-a-knot e le diverse griglie consumano progressivamente il generatore: non sono tutte prove appaiate sulla stessa identica y e sugli stessi tempi. I confronti di piccoli scarti attribuiti al solo bordo andrebbero rifatti con griglie e segnali condivisi. Il costo di ottenere ω tramite autovalori densi o scansione non è incluso nel tempo del singolo solve SOR: dichiararlo quando si parla di costo complessivo. I tempi dipendono dalla macchina; la riproduzione ha cambiato tutte le righe dei tempi e nessuna delle righe numeriche.

**B3:** tutti i metodi vedono lo stesso buco e gli stessi campioni rumorosi della prova. Il seme condiviso fra durate e livelli di rumore permette confronti appaiati utili. I metodi hanno supporti diversi: due estremi per il lineare, 2+2/3+3/4+4 campioni per i polinomi, contesto temporale di 2 s per le spline. Questo va inteso come confronto di queste configurazioni, non di ogni possibile interpolatore o regolarizzazione. Le prove Chebyshev consultano direttamente la verità ai nodi scelti: illustrano correttamente Runge, ma non provano una pipeline di ricampionamento dei dati reali. Ricampionare non può creare nuova informazione sul movimento dentro un buco.

**B4a:** stessi tempi e ingresso per i metodi, riferimento continuo accurato e condiviso; bene la separazione fra ordine con ingresso vero e campionato. L'ingresso sintetico non è linearmente interpolato per costruzione: la formula lineare vince soprattutto perché integra senza errore l'approssimazione d'ingresso condivisa, mentre RK4 aggiunge errore d'integrazione. Rimane errore rispetto alla verità tanh/sinusoidale. La classifica pubblicata è senza rumore e non valuta la qualità di denoising. Il buco è sempre fra 9 e 10 s, e i campioni valutati con/senza buco differiscono: le differenze fra quelle colonne non isolano soltanto l'effetto del buco.

**B4b:** il segnale rumoroso è condiviso fra metodi nella prova e le finestre centrate dichiarano l'attesa futura: bene. F1 e F2 impediscono però di leggere il grafico come un confronto consolidato a pari attenuazione del rumore e pari disponibilità. Il vantaggio di RMSE centrato 0,4 s su EMA resta riprodotto, ma beneficia anche dell'accesso a campioni futuri; è una scelta offline, come dichiarato. Il rumore reale non è stato validato come bianco indipendente: la somiglianza del rapporto B1 a 2,68 è compatibilità, non prova.

**Limite generale:** rumore e assenze dipendenti da scenario possono cambiare le classifiche. La coppia 42,5%/15,7% dimostra dipendenza dai gruppi osservati e contraddice assenze completamente casuali. Non basta a stabilire formalmente un meccanismo MAR/MNAR, né a provare il bias di *qualsiasi* indice possibile. Servono un indice definito e la sua regola di gestione delle assenze. Correggere questa generalizzazione è parte del giudizio sulla claim B1.4, non una contestazione dei conteggi.

## 4. Verifica di tutte le claims e recommendations

Numeri nell'ordine esatto dei rispettivi `results/B*/report.json`. “Sostenuta” significa sostenuta nei casi e nelle statistiche indicate, non prova universale. **B1 è sempre una verifica condizionata agli aggregati salvati**, non una riproduzione sui dati privati. I riferimenti E indicano i comandi e gli output già riportati; F i rilievi con sorgente e correzione.

### B1 — 4 claims; recommendation vuota

| # | Contenuto | Valutazione |
|---|---|---|
| 1 | 63% dei buchi sotto 0,25 s, 76% del tempo mancante oltre 1 s | **Coerente con gli aggregati**, non riprodotta. Le quote arrotondate in tabella sommano 99%; 20%+56%=76%. Formula del codice corretta per i soli buchi interni ai segmenti. Non include assenze ai bordi o pause oltre la segmentazione. |
| 2 | Rumore recuperato 0,39°, rapporto 2,58, ideale 2,68 | **Coerente, con limiti.** 0,391 è la mediana fra sessioni; 2,58 è la mediana dei rapporti, non il rapporto fra le due mediane. Il rumore stimato include movimento e irregolarità. Il valore ideale è verificato analiticamente: per EMA α=0,5, varianza della seconda differenza in uscita `5σ²/6`, contro `6σ²` in ingresso, rapporto **6/√5=2,68328** (E3). |
| 3 | Intervalli correlati, mediana 0,45 | **Coerente con il riepilogo**, non riprodotta sui privati. Non indipendenza è una conclusione legittima se il dato è corretto; non implica stessa correlazione in tutte le sessioni (5°–95°: −0,24–0,77). Trasferimento al generatore da correggere, F3. |
| 4 | 42,5% senza testa in distracted, 15,7% in safe; qualsiasi indice sarebbe distorto trattando i buchi come casuali | **Prima parte coerente; seconda sovrastimata.** Il controllo prova solo un rapporto fra due tassi, non il bias di un indice. “Qualsiasi” e il richiamo generico a missing at random vanno sostituiti con una conclusione condizionata alla regola dell'indice. |

**Recommendation:** stringa vuota, nessun consiglio aggiuntivo da verificare.

### B2 — 7 claims e recommendation

| # | Contenuto | Valutazione |
|---|---|---|
| 1 | Gershgorin ≤0,5 naturale con qualsiasi spaziatura; raggi circa 0,5 | **Sostenuta** dalla derivazione e da E2/E8. La validità a qualsiasi spaziatura deriva dal sistema naturale, non dalle sole prove. |
| 2 | 39, 25, 21 iterazioni su 300 nodi uniformi | **Riprodotta**, E8: tabelle identiche. Sono mediane sui termini noti provati, non costanti universali. |
| 3 | Non normalità; circa n passi di contrazione 1/3 prima del raggio 1/4; NumPy 0,309 | **Parzialmente sostenuta e teoricamente sovrastimata**, F5. Non normalità e sensibilità del raggio sono reali; 1/3 e durata non sono leggi generali. La guardia non misura la traiettoria. |
| 4 | SOR risparmia 16%; migliore scansione 22 contro 21 | **Riprodotta nel disegno**, E8. Vale per scansione discreta 0,90–1,30 a passo 0,02 e tol=1e-12, non per ogni ω o regime asintotico. |
| 5 | Buco terminale not-a-knot: limite 0,91, Jacobi circa invariato, SOR 27 contro 21 | **Riprodotta come mediana dei casi**, E8. Non contraddice dominanza stretta; il limite tende a 1 dal basso. Non prova un teorema per ogni rapporto dei passi; F4 e l'assenza di appaiamento limitano la spiegazione causale. |
| 6 | Iterativi entro 1e-12 da Thomas, Thomas entro 2e-16 da LAPACK | **Riprodotta per i sistemi non degeneri provati**, E8; confronti indipendenti E2 coerenti. Non copre d=0, F6. “Within” è un errore relativo in norma 2, non errore massimo per componente. |
| 7 | Thomas esatto in un passaggio; Jacobi vettoriale e LAPACK più rapidi a certe dimensioni | **Tempi e ordinamento sostenuti**, E8, con tempi diversi sulla macchina di revisione. “Esatto in un passaggio” è impreciso, F12. Il predicato controlla solo parte della frase, soprattutto n=1000; non dimostra ogni attraversamento delle curve. |

**Recommendation:** Thomas, O(n), sistema sempre dominante: **sostenuta**, con “soluzione diretta entro arrotondamento” al posto di “exact”. L'utilità didattica degli iterativi è una valutazione ragionevole; la formula di Young va delimitata, F4.

### B3 — 9 claims e recommendation

| # | Contenuto | Valutazione |
|---|---|---|
| 1 | Accordo Lagrange/Newton a 8 nodi, perdita a 64 | **Sostenuta**, E3/E8 ed oracolo E10. La sola divergenza reciproca non proverebbe che entrambi perdono accuratezza; l'oracolo aggiunge quel controllo. Distinguere Runge da instabilità numerica. |
| 2 | Aggiornamento Newton più economico; Lagrange deve ricominciare | **Tempi del codice sostenuti; necessità generale falsa**, F12. Il confronto dei tempi esegue inoltre operazioni diverse: Lagrange valuta 50 punti, Newton ricostruisce/aggiorna coefficienti. Non è un confronto completo del costo di interpolazione e valutazione. |
| 3 | Runge: 60 e 94° contro 0,015 e 0,22 con Chebyshev | **Sostenuta per quelle funzioni e nodi**; ricalcolo della verità e interpolatori indipendenti coerente, E11. Il vantaggio non prova che un ricampionamento dei campioni registrati raggiunga quegli errori. |
| 4 | Con rumore il grado elevato peggiora; a 2 s grado 7 circa 78° | **Riprodotta**, E3/E8: 0,66359, 1,12238, 1,90060 a 0,4 s; 77,95623 a 2 s per grado 7. Conclusione circoscritta al rumore bianco 0,4° e ai supporti scelti. |
| 5 | Lineare migliore a ogni durata provata con rumore | **Riprodotta come minima mediana a sigma=0,4**, E3/E8. Non significa migliore in ogni prova; non regge a ogni modello di rumore, E5/F9. |
| 6 | Senza rumore ordini alti migliori sui buchi corti; spline diversa di oltre 20% dalla cubica | **Riprodotta**, E3: a 0,4 s 0,09174, 0,06426, 0,20821 rispettivamente cubica/spline/lineare. |
| 7 | Oltre 1 s tutti errano di gradi; movimenti nel buco non lasciano traccia | **Mediane a 2 s sostenute**, E3/E8 (migliore 3,64890°). Spiegazione qualitativa sensata, ma non ogni buco contiene una transizione invisibile e non ogni singola prova ha errore grande. La soglia pratica richiede un criterio, F9. |
| 8 | Estremi spline danno gli stessi valori, contesto lontano | **Sostenuta come equivalenza numerica in queste prove**, E3/E8. Il controllo confronta mediane degli errori, non valori punto per punto; non dimostra identità matematica fra le due spline. Scrivere “differenze trascurabili in questo contesto”. |
| 9 | Stima entro fattore 10 nel 96%, rapporto mediano 0,98; con rumore non testata | **Sostenuta e limite correttamente dichiarato.** E11 riproduce indipendentemente i 900 rapporti: mediana 0,980068 e frazione 0,956667. Il CSV comprende rapporti, non RMSE. Non è un limite garantito; controesempio E9. La seconda frase è confermata dal ramo `sigma==0` del codice. |

**Recommendation:** **da restringere**, F9. “Preferire lineare nei casi sintetici con rumore bianco circa 0,4°, valutando separatamente i buchi lunghi” è sostenibile. Consiglio sul segnale registrato, soglia circa 1 s e pipeline con smoothing richiedono verifiche aggiuntive. Nessuna affermazione di validazione su una verità reale disponibile è giustificata.

### B4a — 6 claims e recommendation

| # | Contenuto | Valutazione |
|---|---|---|
| 1 | Ordini 1,1,2,4,2; RK4 scende a 2 con ingresso campionato | **Riprodotta**, E8; conferma indipendente su griglie irregolari E2. Gli ordini delle formule “exact” sono rispetto all'ingresso continuo, non errore d'integrazione del loro ingresso assunto. |
| 2 | Soglie 2,2,2,79,1; implicito/esatti senza soglia | **Sostenuta a passo costante sul semiasse negativo.** Il controllo AB2 usa il polinomio a passo costante, non il rapporto dei passi variabili. Non è una verifica generale della stabilità della sequenza di campionamento. |
| 3 | Un buco grande amplifica una volta; picchi 6/33/299°, riavvio 0 | **Numeri riprodotti**, E8. Lettura di un singolo passo coerente con le amplificazioni; non è una previsione quantitativa dei picchi dal solo R, perché l'ingresso è forzante. “Riavvio 0” è tautologico rispetto al segnale senza rumore, F10. |
| 4 | Non diverge per sempre; dopo un secondo errore 0,20° | **Recupero tardivo sostenuto; riferimento temporale impreciso**, F10. È RMSE aggregato per t>11, non valore a t=11. Nessuna garanzia per passi grandi ripetuti. |
| 5 | Alpha fisso nasconde τ 48–79 ms, lettura implicita | **Sostenuta**, E8 e algebra. La lettura esatta alternativa dà 69–114 ms e mediana 92 ms, correttamente mostrati in tabella. |
| 6 | In jitter senza rumore lineare esatto 0,029°, RK4 0,033°, implicito 0,151°, mantenuto/fisso 0,405° | **Riprodotta**, E8. La frase “then RK4” è vera nella tabella, ma il predicato verifica solo che l'esatto sia primo e che mantenuto/fisso superino implicito; non verifica RK4 secondo. Non trasferire la classifica al denoising rumoroso. |

**Recommendation:** formula esatta con ingresso lineare e τ scelto: **sostenuta come integratore del modello assunto**, stabile per ogni h>0 e di secondo ordine rispetto a ingresso liscio campionato, con F11 per passi minuscoli. Riavviare dopo buchi lunghi è una politica da motivare e confrontare anche contro il filtro continuo e con rumore, F10; non una garanzia di accuratezza o conservazione della dinamica passata.

### B4b — 6 claims e recommendation

| # | Contenuto | Valutazione |
|---|---|---|
| 1 | Equazioni normali degradano da 10 s e falliscono da 60 s; centrate circa 5e-16 | **Riprodotta nei 50 casi per tempo**, E8; fit centrati indipendenti E2. Non è una soglia fisica universale a 60 s: dipende da grado, finestra, scala e precisione. “Exact” significa entro arrotondamento nel confronto. |
| 2 | Anche QR ha bisogno di centratura; errore 3e-4 e condizione circa 1e24 dopo un'ora | **Riprodotta e spiegazione qualitativa corretta**, E8/E2. La dipendenza da κ o κ² è un avvertimento di sensibilità, non una proporzionalità misurata del valore interpolato. |
| 3 | EMA ritarda 58 ms e lascia 0,47, centrato 0,4 s lascia 0,47 e RMSE 0,26 contro 0,95, attesa 0,2 s | **RMSE, ritardi e attesa sostenuti; attenuazione di rumore non rappresentativa**, F1. La parità apparente non regge al riferimento indipendente. Ritardo nullo è empirico; la copertura non è dichiarata, F2. |
| 4 | Causali poco ritardo, estrapolano, nessuno denoisa quanto EMA; pari rumore non confrontato | **Parzialmente sostenuta.** Poco ritardo e assenza di confronto a pari rumore sono veri nei casi provati. Rumore da ricalcolare, F1: anche dopo la correzione il miglior causale dei casi controllati resta peggiore dell'EMA. “Estrapolano” è matematicamente errato per questa implementazione, F12. |
| 5 | Grado 3 lascia più rumore nei causali; nei centrati differenze entro 0,02 | **Numeri del seme 1 riprodotti, generalizzazione da ricalcolare**, F1. Il predicato verifica solo il causale 0,4 s, non il massimo scarto fra centrati dichiarato nella frase. I pesi E4 confermano la tendenza grado 3 più rumoroso nelle configurazioni confrontate, ma non autorizzano tutti i numeri originali. |
| 6 | Aumentando τ si scambia rumore per ritardo, 87/161/288 ms | **Ritardi riprodotti e tendenza corretta**, E8. La guardia controlla soltanto l'ordine dei ritardi, non la riduzione del rumore; E4 conferma indipendentemente che il filtro esatto 92 ms ha riduzione di rumore coerente con i pesi, mentre le stime numeriche originali vanno aggiornate. Il ritardo del filtro non è in generale uguale a τ per tutti gli ingressi. |

**Recommendation:** **ragionevole come candidata, da rivalutare dopo F1/F2**. Offline il fit centrato 0,4 s ha buon RMSE sui segnali provati; online l'esponenziale è una scelta semplice e stabile. Il compromesso dichiarato rumore/ritardo va rifatto e la scelta della larghezza non è stata validata su segnali reali con buchi dipendenti dal comportamento.

## 5. Test: 24 errori introdotti da questa revisione

Non ho usato `tools/mutations.py` o `tools/random_mutations.py` dell'autore per il conteggio. Il mio runner modifica una sola riga in una copia dedicata, esegue tutti i 64 test B in un processo nuovo e ripristina il file. Le 24 sostituzioni sono sintatticamente valide; nessun errore è conteggiato come intercettato perché il runner non funzionava. Non ci sono timeout o errori di raccolta nell'esecuzione finale.

**Comando:** `.venv/bin/python audit_mutations.py`. **Output finale: `CAUGHT 20 SURVIVED 4 TOTAL 24`**, cioè **83,3% intercettati** in questo campione mirato. Non è una stima statistica della probabilità di trovare qualunque bug. I test A non sono inclusi nel singolo mutante; la suite completa originale E1 è passata. La ricerca nei test non B non ha trovato ulteriori riferimenti ai moduli/metodi B.

| ID | Errore introdotto | Esito / output pytest |
|---|---|---|
| M01 | Segmentazione MAX_STEP 1 → 0,2 s | Intercettato: 1 failed, 63 passed |
| M02 | Inversione EMA α 0,5 → 0,25 | Intercettato: 1 failed, 63 passed |
| M03 | Rumore: √6 → √4 | Intercettato: 1 failed, 63 passed |
| M04 | Rimozione della memoria dal jitter | Intercettato: 1 failed, 63 passed |
| M05 | Termine noto spline dimezzato | Intercettato: 4 failed, 60 passed |
| M06 | Segno sbagliato sul bordo not-a-knot | Intercettato: 1 failed, 63 passed |
| M07 | Segno sbagliato nell'eliminazione Thomas | Intercettato: 8 failed, 56 passed |
| M08 | Segno sbagliato nel contributo inferiore Jacobi | Intercettato: 2 failed, 62 passed |
| M09 | SOR ignora ω | Intercettato: 1 failed, 63 passed |
| M10 | Arresto alla radice della tolleranza | Intercettato: 3 failed, 61 passed |
| M11 | Limite GS: minimo invece del massimo | Intercettato: 1 failed, 63 passed |
| M12 | Somma invece di differenza nel denominatore delle differenze divise | Intercettato: 7 failed, 57 passed |
| M13 | Somma invece di prodotto nel nuovo coefficiente Newton | Intercettato: 2 failed, 62 passed |
| **M14** | **Hold usa il campione futuro** | **Sopravvive: 64 passed** |
| M15 | Interpolazione lineare con verso temporale invertito | Intercettato: 1 failed, 63 passed |
| M16 | Stima dell'errore raddoppiata | Intercettato: 1 failed, 63 passed |
| **M17** | **AB2 impone r=1 sui passi variabili** | **Sopravvive: 64 passed** |
| **M18** | **AB2 parte con Euler invece di Heun** | **Sopravvive: 64 passed** |
| M19 | Mantenimento dell'ingresso sull'estremo opposto | Intercettato: 1 failed, 63 passed |
| M20 | Segno della pendenza nell'ingresso lineare | Intercettato: 2 failed, 62 passed |
| M21 | Finestra causale include il futuro | Intercettato: 1 failed, 63 passed |
| M22 | Segno del ritardo invertito | Intercettato: 2 failed, 62 passed |
| **M23** | **Ricerca del ritardo limitata a ±150 ms** | **Sopravvive: 64 passed** |
| M24 | Formula Young sostituita da ω=1 | Intercettato: 1 failed, 63 passed |

**I quattro sopravvissuti non sono equivalenti al codice dichiarato.** Comando E8:

- M14: in un buco su una rampa, hold corretto **[3,3]**, mutante **[6,6]**.
- M17: su `t=[0;0,04;0,2;0,25]`, `x=[0;1;−1;2]`, τ=0,2, AB2 corretto **[0;0,1;2,26;1,2825]**, mutante **[0;0,1;1,18;0,25]**.
- M18: stessi dati, mutante **[0;0;2,4;1,378125]**. Euler come avvio può ancora preservare l'ordine globale 2: un test di ordine non identifica l'avvio Heun promesso.
- M23: ritardo vero **0,25 s**, originale **0,25**, mutante **0,15**.

**Rilievo medio sui test:** `tests/test_b3.py:45–57` verifica hold esatto soltanto sui segnali costanti; `tests/test_b4a.py:15–26,38–45` non controlla una formula AB2 su passi diversi né l'avvio; `tests/test_b4b.py:48–53` prova solo ritardi entro 120 ms. Aggiungere casi diretti per queste quattro proprietà, oltre ai casi F6 e F7. Questa raccomandazione è supportata dai comandi E6/E8 e dai rispettivi output, non dalle percentuali dell'autore.

## 6. Privacy: cosa è verificato e cosa resta aperto

Il percorso standard riuscito non restituisce nomi di cartelle/file, campi extra o timestamp assoluti; B1 salva distribuzioni e aggregati, non sessioni individuali. Il root privato viene cercato solo dopo configurazione esplicita. Ho verificato queste proprietà nel codice, nei JSON salvati e con la fixture E7.

Non posso certificare che nei dati reali non vi siano informazioni identificanti in `scenario_label`, che una specifica traiettoria non sia riconoscibile da chi possiede altri dati, o che i log di un server già usato siano privi di percorsi privati. Non ho letto sessioni o log esterni. F8 documenta due percorsi concreti ancora aperti, separando il passaggio in UI effettivamente riprodotto dall'ipotesi di registrazione dell'eccezione nei log di un server.

## 7. Cosa non ho potuto convalidare

- Conteggi, quantili e rumore originali di B1: mancano le sessioni. Ho controllato la coerenza interna e il trasferimento al generatore, non l'origine empirica dei valori.
- Ipotesi sul registratore: α=0,5, effettivo riavvio EMA dopo assenze, frame visti dall'EMA ma non salvati. L'inversione è corretta sotto quelle ipotesi, non una ricostruzione garantita dei dati raw.
- Rumore vero indipendente/bianco, velocità delle transizioni, durate delle fissazioni e dipendenza dei buchi dai comportamenti: non sono identificati dai soli aggregati B1. I modelli alternativi della revisione sono prove di sensibilità, non stime di quei fenomeni.
- Prestazioni su persone con verità angolare nota, qualità di un indice finale di distrazione, soglie di rischio accettabili o falsi allarmi: non sono dimostrate da B1–B4.
- Previsione realmente registrata prima dei risultati: `history.txt` elenca design e previsioni prima dell'implementazione, ma date e cronologia testuale sono evidenza debole. `predicted_in_advance=true` è il default di `report.save`, non una certificazione indipendente.
- Aspetto grafico completo nel browser: ho controllato i dati restituiti dalle API e il codice UI, non svolto una verifica visiva di ogni pagina. Il difetto F7 è riprodotto direttamente nei dati dell'API.

## 8. Cinque domande probabili del professore

1. **Da dove viene il sistema dei momenti e perché Thomas è sicuro anche con not-a-knot?** Derivare continuità della derivata, eliminazione degli estremi e margine di dominanza. Distinguere la garanzia del sistema spline dalla generica matrice tridiagonale.
2. **Perché Gauss-Seidel osservato può scendere più lentamente di ρ^k, e cosa autorizza davvero Young?** Distinguere norma, raggio, errore/residuo e transitorio dipendente dai dati; discutere il controesempio not-a-knot con spettro immaginario.
3. **La vittoria del lineare dimostra qualcosa sui dati registrati?** Spiegare modello di rumore, supporto dei metodi, scelta della mediana, dipendenza dei buchi dal comportamento e cambi di classifica con rumore correlato. Motivare una soglia con un errore accettabile, non soltanto “circa 1 s”.
4. **Come deriva AB2 a passi variabili e perché RK4 diventa di ordine 2 con ingresso campionato?** Integrare l'interpolante delle derivate, separare errore sull'ingresso da errore di integrazione e spiegare perché una grande amplificazione isolata non equivale a divergenza permanente.
5. **Come si misura in modo equo il compromesso rumore–ritardo?** Ricavare i pesi del fit e la varianza del rumore, usare rumore nuovo fra prove, rendere visibile la copertura e distinguere allineamento del segnale da attesa necessaria per una finestra centrata. Spiegare quali informazioni personali possono attraversare lettore, UI ed eccezioni.
