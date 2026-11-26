# TODO (cose da fare a mano)

## Da rivedere (dopo le correzioni delle revisioni)
- [ ] A4: "Starting error" a 150: GN deve spesso fallire, gli altri per lo più no (CG-FR ora riparte ogni 6 passi)
- [ ] A7, scheda Results: leggere la tabella per gruppi e il verdetto
- [ ] Leggere le raccomandazioni: ora sono separate e dichiarate come opinioni
- [x] Seconda revisione esterna fatta e corretta
- [ ] Decidere se aggiornare la proposta: criterio di affidabilità (covarianza con Huber, nessuna soglia fissa) e Gershgorin (inutile qui)
- [ ] Decidere se e quando fare push (prove di ordine più solide)

## Decisioni
- [x] Stile della UI approvato (`mockups/a4.html`)
- [ ] Altre precisazioni prima di partire con A?
- [ ] Confermare: metodi confrontati scritti da zero, librerie solo come riferimento
- [ ] Decidere se correggere la proposta: BIWI (§2.3), soglia occhio (vale solo per il gaze), EMA come Eulero esplicito, dominio "guida"

## Per la verifica di A su dati reali (passo A8, non blocca i passi precedenti)
- [x] Consenso di entrambi alle riprese
- [x] Webcam disponibili: un Mac e un PC Windows
- [x] Deciso: riprese di entrambi sempre sul Mac
- [x] Disattivare l'inquadratura automatica (Center Stage) e altri effetti video
- [x] Risoluzione: 1920 x 1080, la predefinita (usare la stessa nelle riprese)
- [x] Stampare `calibration/chessboard_A4.pdf` al 100% (senza "adatta alla pagina") e verificare che la linea misuri 100 mm
- [x] Incollarla su cartoncino rigido o compensato, ben piatta
- [x] Lanciare `.venv-capture/bin/python tools/calibration_capture.py`: finestra con anteprima, spazio per salvare, fino a 25 foto e copertura verde di tutta l'immagine
- [ ] Registrare 2 riprese a testa con `.venv-capture/bin/python tools/record_session.py A 1 glasses` (poi `A 2`, `B 1`, `B 2`, con `glasses` o `no-glasses`): circa 4 minuti; facoltativa `A 3 no-glasses`, la voce guida tutto
  - [ ] Center Stage spento, stesso Mac della calibrazione, luce uniforme, viso a circa 50 cm
  - [ ] Avere il telefono a portata di mano (serve in due momenti)
- [x] Annotare gli sguardi al telefono: lo fa la registrazione da sola
- [ ] Tenere i video fuori dal repo

## Più avanti
- [ ] Slide: decidere se e come farle
- [x] Commit locali sul ramo `project-a`
