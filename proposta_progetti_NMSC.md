# Proposta di progetto d'esame

**Numerical Methods for Scientific Computing** (LM-18, A.A. 2026/27) · Prof. S. Boscarino

## Metodi numerici per la stima di head pose e gaze in un sistema di rilevamento della distrazione alla guida

---

## 1. Contesto applicativo

Il punto di partenza è una pipeline di computer vision già esistente (progetto Sigillum), che a partire dal flusso video di una camera frontale estrae con MediaPipe Face Mesh circa 478 landmark facciali per frame e ne ricava orientamento della testa (yaw, pitch, roll) e direzione dello sguardo. L'obiettivo applicativo è stabilire se il guidatore sta distogliendo l'attenzione dalla strada, ad esempio per guardare il telefono.

Nella versione attuale la pipeline presenta tre problemi di natura numerica:

- la stima della posa degrada in modo non controllato per rotazioni ampie e landmark occlusi (mano o telefono davanti al viso);
- l'affidabilità della stima è decisa con una soglia empirica su una grandezza geometrica (larghezza apparente dell'occhio), senza una giustificazione teorica;
- il segnale temporale è filtrato con una media mobile esponenziale (EMA) a parametro fisso, i frame scartati lasciano lacune, e il campionamento non è uniforme (frame rate variabile).

Si propongono due progetti distinti, che condividono dati e infrastruttura ma usano metodi disgiunti del programma: il **Progetto A** lavora sul singolo frame (problema geometrico), il **Progetto B** sulla serie temporale delle stime.

---

## 2. Progetto A — Stima robusta della head pose e misura di affidabilità

### 2.1 Formulazione

Dati $n$ landmark 2D $u_i$ e i corrispondenti punti di un modello 3D del volto $X_i$, con matrice intrinseca $K$ della camera, si cerca la posa $\theta = (\omega, t) \in \mathbb{R}^6$, con $\omega$ vettore di Rodrigues, che minimizza l'errore di riproiezione (problema Perspective-n-Point):

$$
\min_\theta F(\theta) = \frac{1}{2} \sum_i \left\| u_i - \pi\big( K ( R(\omega) X_i + t ) \big) \right\|^2 = \frac{1}{2} \| r(\theta) \|^2
$$

È un problema di minimi quadrati non lineari in 6 incognite con $2n$ residui; $J(\theta) \in \mathbb{R}^{2n \times 6}$ è lo Jacobiano dei residui.

### 2.2 Metodi e confronti

- **Inizializzazione lineare (DLT).** Il problema linearizzato $Ap = 0$ si risolve con la SVD (vettore singolare destro associato a $\sigma_{\min}$). Si mostra l'effetto della normalizzazione dei dati (Hartley) sul numero di condizionamento di $A$.
- **Risolutori iterativi a confronto.** Gauss-Newton e Levenberg-Marquardt, confrontati con discesa del gradiente, gradiente coniugato non lineare (Fletcher-Reeves / Polak-Ribière) e ADAM. Si studiano ordine di convergenza (lineare contro quadratica nel caso a residuo nullo), numero di iterazioni, costo per iterazione e criteri d'arresto (su $\|\nabla F\|$, su $\|\Delta\theta\|$ e sulla variazione relativa di $F$).
- **Sottoproblema lineare a ogni passo.** Il passo di Gauss-Newton $J^T J \delta = -J^T r$ viene risolto con equazioni normali e Cholesky, con fattorizzazione QR di $J$ e con SVD. Poiché $\kappa(J^T J) = \kappa(J)^2$, si mostra sperimentalmente la perdita di cifre significative (cancellazione numerica) per pose vicine alla degenerazione.
- **Minimi quadrati robusti.** Per gestire landmark errati (occlusioni) si introduce una funzione di perdita di Huber risolta per IRLS (minimi quadrati pesati iterati), confrontata con la formulazione standard al variare della frazione di outlier.
- **Misura di affidabilità.** Si sostituisce la soglia empirica attuale con un criterio basato sul condizionamento del problema: $\sigma_{\min}(J)$ e $\kappa(J)$ alla soluzione, e la covarianza approssimata $\Sigma_\theta \approx s^2 (J^T J)^{-1}$. Il minimo autovalore della matrice $6 \times 6$ $J^T J$ si calcola con il metodo delle potenze inverse; i cerchi di Gershgorin forniscono un controllo preliminare a costo trascurabile.
- **Warm start temporale.** Inizializzazione con la posa del frame precedente al posto della DLT: riduzione delle iterazioni e del rischio di convergere a minimi locali.

### 2.3 Esperimenti e metriche

- **Dati sintetici** con posa nota: proiezione del modello 3D con rumore gaussiano di varianza controllata, frazione variabile di outlier, sweep dello yaw da 0° a 90°.
- **Dati reali:** registrazioni della pipeline esistente; per la verità a terra si valuta un dataset pubblico di head pose (es. BIWI Kinect Head Pose).
- **Metriche:** errore angolare in gradi, tasso di convergenza, iterazioni, tempo per frame, e correlazione tra $\kappa(J)$ e l'errore effettivo (curva ROC del criterio di affidabilità).

---

## 3. Progetto B — Elaborazione numerica della serie temporale

### 3.1 Formulazione

Dal Progetto A (o dalla pipeline esistente) si ottiene una serie $x_k = x(t_k)$ di angoli di testa e sguardo, campionata su istanti $t_k$ non equispaziati, con rumore di misura e campioni mancanti (frame marcati come non affidabili). Si vuole:

1. filtrare il rumore con un ritardo controllato;
2. ricostruire i campioni mancanti;
3. calcolare un indice di distrazione.

### 3.2 Metodi e confronti

- **Filtro esponenziale come ODE.** L'EMA $y_k = y_{k-1} + \alpha (x_k - y_{k-1})$ è il metodo di Eulero esplicito applicato a $\tau y' = x(t) - y$, con $\alpha = h/\tau$. Se ne analizzano consistenza, ordine e regione di assoluta stabilità ($h < 2\tau$), e il comportamento con passo variabile $h_k$. Confronto con Eulero implicito, Heun e RK4, e con la soluzione esatta $\alpha_k = 1 - e^{-h_k/\tau}$.
- **Ricostruzione dei campioni mancanti.** Interpolazione polinomiale nelle forme di Lagrange e di Newton (differenze divise, adatte a nodi non equispaziati e aggiornabili in modo incrementale), con stima dell'errore di interpolazione. Si mostra il fenomeno di Runge su lacune lunghe e il confronto con nodi di Chebyshev (su ricampionamento) e con spline cubiche (naturali e not-a-knot).
- **Sistema lineare delle spline.** Il sistema tridiagonale per i momenti viene risolto con l'algoritmo di Thomas (LU per matrici tridiagonali, $O(n)$) e con Jacobi, Gauss-Seidel e SOR. La matrice è a diagonale strettamente dominante: la convergenza dei metodi iterativi si dimostra e si stima con Gershgorin (limite sul raggio spettrale della matrice di iterazione); si studia il parametro ottimo di SOR.
- **Smoothing ai minimi quadrati su finestra mobile** (tipo Savitzky-Golay): fit polinomiale locale risolto con equazioni normali e con QR. Confronto con l'EMA sul compromesso tra riduzione del rumore e ritardo introdotto.
- **Indice di distrazione come integrale.** $D(T) = \int_T g(\theta(t))\, dt$, con $g$ funzione (sigmoide liscia) della deviazione dello sguardo dalla direzione della strada. Si calcola con formule composite dei trapezi e di Simpson su griglia non uniforme, con Romberg e quadratura adattiva sulla spline ricostruita; verifica sperimentale dell'ordine di convergenza.
- **Propagazione dell'incertezza con Monte Carlo.** Perturbazione dei landmark secondo il modello di rumore stimato, distribuzione risultante di $D$ e probabilità di falso allarme; convergenza $O(N^{-1/2})$ dello stimatore.

### 3.3 Esperimenti e metriche

- Traiettorie sintetiche con verità nota (movimenti della testa simulati con rumore, jitter temporale del campionamento e lacune di lunghezza controllata).
- Registrazioni reali della pipeline, con eventi di distrazione annotati.
- **Metriche:** RMSE rispetto alla verità, ritardo introdotto dal filtro (in ms, via cross-correlazione), jitter residuo, tasso di falsi allarmi, costo computazionale.

---

## 4. Copertura del programma

| Argomento del programma | Lez. | Progetto A | Progetto B |
|---|---|---|---|
| Aritmetica floating point, cancellazione numerica | 1–2 | κ(JᵀJ) = κ(J)², perdita di cifre nelle equazioni normali | — |
| Norme, autovalori, QR, SVD | 3 | DLT via SVD, QR del passo GN | QR nello smoothing locale |
| Metodi diretti: Gauss, LU, Cholesky, condizionamento | 4–5 | Cholesky su equazioni normali, condizionamento | Thomas (LU tridiagonale) |
| Metodi iterativi: Jacobi, Gauss-Seidel, SOR | 6 | — | Sistema delle spline |
| Gershgorin, metodo delle potenze (inverse) | 7 | σ_min di JᵀJ, controllo preliminare | Raggio spettrale della matrice di iterazione |
| Interpolazione: Lagrange, Newton, errore, Chebyshev | 8–10 | — | Ricostruzione dei campioni mancanti |
| Spline e minimi quadrati | 11 | Minimi quadrati non lineari, IRLS | Spline cubiche, Savitzky-Golay |
| Ottimizzazione: gradiente, gradiente coniugato, ADAM | 12 | Confronto dei risolutori | — |
| Equazioni non lineari: Newton, convergenza, arresto | 13 | Gauss-Newton e LM, ordine, criteri d'arresto | — |
| Quadratura: Newton-Cotes, composite, Romberg, adattiva, Monte Carlo | 14–15 | — | Indice di distrazione, Monte Carlo |
| ODE: Runge-Kutta, multistep | 16 | — | EMA come Eulero esplicito, confronto con RK |
| Reti neurali, PINN | 17 | — | — |

La parte sulle PINN (lezione 17) non è coperta: non ha un'applicazione naturale in questo contesto e non si ritiene opportuno forzarla.

---

## 5. Implementazione

- I metodi numerici oggetto di studio vengono implementati da zero; le implementazioni di libreria (es. `solvePnP` di OpenCV, routine LAPACK) sono usate solo come riferimento per validare i risultati.
- L'estrazione dei landmark resta affidata a MediaPipe e non è oggetto della valutazione.
- Linguaggio: da concordare (vedi sotto). La pipeline esistente è in Python.

---

## 6. Punti da concordare

1. È accettabile presentare due progetti sullo stesso sistema applicativo, dato che affrontano sottoproblemi diversi con metodi disgiunti del programma?
2. È possibile usare Python/NumPy invece di MATLAB, per integrare il codice nella pipeline esistente? In alternativa, i metodi possono essere sviluppati in MATLAB e poi portati.
3. L'ampiezza proposta è adeguata, oppure è preferibile ridurre il numero di metodi a confronto e approfondire l'analisi teorica di alcuni?
4. È richiesta o gradita una componente sulle PINN, oppure la copertura attuale è sufficiente?
