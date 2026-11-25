# TODO (cose da fare a mano)

## Da rivedere al ritorno (A4-A7 fatti in autonomia)
- [ ] A4: pagina Solvers, "Starting error" a 150: GN e CG-FR devono spesso fallire, LM e CG-PR no
- [ ] A5: Outliers 20% sparsi, poi 40% concentrati: Huber regge nel primo caso, cede nel secondo
- [ ] A6: velocità 20 e poi 600: confrontare le tre partenze
- [ ] A7: "Only visible points" acceso e spento mentre cambia lo yaw; guardare la curva
- [ ] Leggere previsione e verdetto di A4-A7 (scheda Results) e contestare ciò che non convince
- [ ] Decidere se aggiornare la proposta: criterio di affidabilità (covarianza, non kappa) e Gershgorin (inutile qui)

Solo compiti dell'utente. Il piano tecnico è in `PLAN.md`.

## Decisioni
- [x] Stile della UI approvato (`mockups/a4.html`)
- [ ] Altre precisazioni prima di partire con A?
- [ ] Confermare: metodi confrontati scritti da zero, librerie solo come riferimento
- [ ] Decidere se correggere la proposta: BIWI (§2.3), soglia occhio (vale solo per il gaze), EMA come Eulero esplicito, dominio "guida"

## Per la verifica di A su dati reali (passo A8, non blocca i passi precedenti)
- [x] Consenso di entrambi alle riprese
- [x] Webcam disponibili: un Mac e un PC Windows
- [x] Deciso: riprese di entrambi sempre sul Mac
- [ ] Disattivare l'inquadratura automatica (Center Stage) e altri effetti video
- [ ] Usare sempre la stessa risoluzione per calibrazione e riprese, e annotarla
- [ ] Stampare una scacchiera e incollarla su cartoncino rigido
- [ ] Fotografarla da una ventina di angolazioni, per calibrare K (webcam del Mac, stessa risoluzione delle riprese)
- [ ] Registrare 3 video a testa, 1-2 minuti, con `record.py -rec` di Sigillum:
  - [ ] yaw lento, sinistra-destra fino al profilo
  - [ ] occlusioni: mano e telefono davanti al viso
  - [ ] uso naturale, con sguardi al telefono
- [ ] Annotare inizio e fine degli sguardi al telefono nei video di uso naturale
- [ ] Tenere i video fuori dal repo

## Più avanti
- [ ] Slide: decidere se e come farle
- [ ] Decidere quando fare commit e push
