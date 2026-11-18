# TennisVision — piano di sviluppo della tesi

> Documento di riferimento per le prossime sessioni Codex. Ultima analisi: 18 novembre 2026. Branch esaminato: `tesi` (`a6f7d86`), confrontato con `main` (`6548436`). L'analisi è del codice e dei test disponibili, non una validazione sperimentale su video reali.

## Contesto, obiettivo e vincoli

Tesi triennale in Informatica: costruire e validare una baseline quantitativa, interpretabile e scientificamente fondata del **vantaggio posizionale durante uno scambio di tennis**. Il relatore ha indicato come punto di partenza Carvalho et al. (2013), *Dynamics of players’ relative positioning during baseline rallies in tennis*, DOI [10.1080/02640414.2013.792944](https://doi.org/10.1080/02640414.2013.792944). Il PA Index descrive la geometria relativa dei giocatori; **non è una probabilità di vincere il punto**.

La prima esecuzione autorizzava soltanto la creazione di questo file. Una richiesta successiva dell'utente ha autorizzato l'intervento sulla provenienza e qualità delle posizioni descritto in fondo al documento. Non fare checkout distruttivi, reset, merge, rebase, commit o push senza un'autorizzazione successiva. Il repository non conteneva un `AGENTS.md` al momento dell'analisi; se comparirà, leggerlo e rispettarlo. Si può proporre di aggiungervi un riferimento a questo piano senza sovrascrivere istruzioni esistenti.

## Stato Git e confronto dei branch

`git fetch origin` è riuscito dopo la richiesta di accesso a `.git`, che nel sandbox era di sola lettura. La working tree era pulita prima della creazione di questo file. `git merge-base main tesi` restituisce `65484362f61e26a15f00b1b853a7ef60aef6b91e`: `tesi` è un commit avanti rispetto a `main`, senza divergenza. L'unico commit aggiunto è `a6f7d86` (*feat: add first version of tesi implementation (not revised yet)*). Il confronto seguente usa `main...tesi`, cioè il merge-base corretto.

File **modificati**: `.gitignore`, `README.md`, `main.py`, `tennisvision/detect/{ball,court,players}.py`. File **aggiunti**: `docs/tactical_analysis.md`, `pyproject.toml`, `uv.lock`, `tennisvision/tactics/{__init__,export,features,models,positional_advantage,reachability}.py`, `tests/test_tactics.py`. File **eliminato**: `requirements.txt` (dipendenze trasferite a `pyproject.toml`/`uv.lock`). `git diff --check main...tesi` non ha segnalato errori di whitespace. Le differenze di `.gitignore` includono l'esclusione di `Papers/` e dei file `.uv/`/`*.egg-info/`.

| Funzionalità | `main` | `tesi` | Evidenza e stato |
|---|---|---|---|
| Video e CLI | Input video, output MP4, cache opzionale | Flag tattici e percorso CSV | `main.py:33-104`, `main.py:107-133`, `tennisvision/video.py:15-58,83-108`; integrazione CLI presente, non verificata end-to-end |
| Campo e coordinate metriche | YOLO pose, 14 keypoint, omografia per frame e smoothing | Stessa pipeline; import YOLO reso opzionale nei test numerici | `tennisvision/detect/court.py:103-169`, `tennisvision/geometry.py:29-58,62-108,132-183`, `main.py:271-304`; implementato, accuratezza reale non misurata |
| Giocatori | YOLO + tracker, selezione per metà campo, interpolazione breve | Stessa logica; import YOLO opzionale per test | `tennisvision/detect/players.py:23-35,37-123,182-303`, `main.py:306-345`; implementato, identità persistente e contatto a terra da validare |
| Pallina/eventi/statistiche | Rilevamento, smoothing, colpi, rimbalzi, statistiche e classificazione euristica | Invariati; il modulo tattico ne riusa gli output | `main.py:347-394`, `tennisvision/smoothing.py`, `tennisvision/events.py:22-156,243-310`, `tennisvision/analytics.py:34-56,145-251`; implementati, errori da misurare |
| Minimap e video annotato | Disponibili | Invariati; il PA non è disegnato sul video | `tennisvision/viz.py:267-342,399-469`, `main.py:440-466`; disponibili |
| PA Index | Assente | `carvalho_position_score`, `carvalho_pa_index`, estrazione per frame | `tennisvision/tactics/positional_advantage.py:16-74`, `tennisvision/tactics/features.py:202-209`; formula coerente col paper, validità empirica aperta |
| Velocità/direzione tattica | `player_speeds` in km/h, mancanti trattati come zero | `estimate_player_kinematics` con NaN, finestra retrospettiva e segmenti | `tennisvision/analytics.py:145-174`, `tennisvision/tactics/features.py:58-114`; seconda stima distinta dalla prima, da armonizzare |
| Reachability | Assente | Baseline e variante dinamica euristiche, bersaglio da prossimo rimbalzo | `tennisvision/tactics/reachability.py:16-108`, `tennisvision/tactics/features.py:116-166,211-261`; sperimentale, non formula di Carvalho |
| Export analitico | Nessun export strutturato delle traiettorie; solo video/cache pickle | CSV per frame e giocatore su richiesta | `tennisvision/tactics/export.py`, `main.py`; ora include qualità del fit e provenienza box, ma non ID scambio |
| Test | Geometria, giocatori, eventi, smoothing | 10 test tattici nel commit `tesi`, più un test di provenienza/qualità nell'intervento successivo | `tests/test_*.py`; 26 test complessivi passati, senza video/pesi reali |

La documentazione `README.md` e `docs/tactical_analysis.md` descrive il modulo tattico, ma non costituisce prova di accuratezza sul campo. Il codice conferma il calcolo e il CSV opzionale, non la validazione sperimentale.

## Pipeline effettiva e disponibilità temporale

`main.main()` legge metadati e frame tramite `VideoReader`, riaprendo il video a ogni passaggio. `CourtKeypointDetector.detect_frames` produce `(N,14,2)` con NaN per i keypoint non rilevati. `court_visible` richiede almeno 8 keypoint per default; gap fino a 5 frame sono riempiti, poi `smooth_court_keypoints` applica una mediana locale per segmento e `fit_court_sequence` stima un'omografia per frame (`main.py:271-293`). Il raffinamento sulle linee bianche è opzionale (`main.py:296-304`, `main.py:170-238`).

`PlayerTracker.track_frames` produce per frame `{track_id: [x1,y1,x2,y2,confidence]}`. Nel modo standard usa `YOLO.track(..., persist=True)`; `--player-court-crops` passa a `predict` full-frame più crop di recupero, quindi non offre gli stessi ID persistenti (`tennisvision/detect/players.py:59-122`). I rilevamenti fuori vista del campo vengono scartati. `select_players` assegna P1 alla metà vicina/inferiore e P2 alla lontana/superiore in ogni segmento visibile, preferendo ID o vicinanza precedente; interpola bounding box per gap interni fino a `--player-max-gap` (default 15). Se in un segmento uno dei due non è mai trovato, la selezione del segmento viene abbandonata (`main.py:320-338`; `tennisvision/detect/players.py:182-303`). `players_court[i]` proietta il **centro inferiore del bounding box** con l'omografia del frame (`main.py:340-345`; `foot_point` in `tennisvision/detect/players.py:23-35`). Sono coordinate comuni in metri **se** keypoint, orientamento del campo e box sono corretti.

`BallDetector.detect_frames` sceglie il candidato YOLO con confidenza massima e restituisce `(N,3)` in pixel (`tennisvision/detect/ball.py:40-68`). Seguono filtro rispetto al campo, rimozione di hotspot statici, smoother parabolico e proiezione con omografia (`main.py:347-379`; `tennisvision/smoothing.py`). La proiezione della pallina **in aria** sul piano del campo non è la sua posizione fisica 2D: l'approssimazione ha senso al contatto col suolo. `detect_hits` cerca inversioni longitudinali e contatto vicino al box in pixel; `detect_bounces` cerca inversioni verticali in pixel escludendo vicinanza a colpi/giocatori (`tennisvision/events.py:22-156,243-310`). Gli eventi sono liste di indici di frame, senza confidenza o etichette di verità.

`compute_stats` crea `MatchStats`/`ShotStat`: classificazione serve/volley/groundstroke da posizione, velocità giocatori e stima velocità pallina fra colpi (`tennisvision/analytics.py:34-56,145-251`). Il criterio di inizio scambio è un gap di 3 secondi fra colpi, non una segmentazione esplicita degli scambi (`tennisvision/analytics.py:199-204`). Il renderer disegna box, pallina, campo, minimappa e scheda statistiche e salva MP4 (`main.py:440-466`, `tennisvision/viz.py`).

Nel branch `tesi`, solo con `--tactical-analysis` o `--tactical-export`, `extract_tactical_features` consuma `players_court`, segmenti, `ball_court` e rimbalzi (`main.py:396-435`). Tiene array per frame/giocatore di posizione, velocità/direzione, score individuale, PA, target e margini di raggiungibilità, con validità e NaN (`tennisvision/tactics/models.py:42-80`). I timestamp sono `frame_index/fps`, non timestamp letti dal contenitore video (`tennisvision/tactics/features.py:47-56`). `export_tactical_csv` scrive due righe per frame, con `video_id`, indice, timestamp e segmento (`tennisvision/tactics/export.py:13-112`). Senza export, il PA rimane in memoria e non compare nel video. La cache pickle conserva solo gli output delle inferenze richieste, non una serie tattica versionata (`main.py:107-133`).

**Scambio specifico:** il video può essere tagliato esternamente e il CSV filtrato per frame; mancano `--start/--end`, `rally_id`, confini di scambio verificati e associazione evento-riga. I segmenti di visibilità del campo delimitano inquadrature, non scambi. Le posizioni sono una sequenza allineata ai frame e i mancanti restano assenti o sono interpolati nei box; dal primo intervento successivo all'analisi il CSV distingue rilevato/interpolato/mancante. P1/P2 sono *lati di campo*, non identità anagrafiche costanti dopo tagli o cambio campo.

## Fonte scientifica: definizione esatta

PDF letto: `Papers/Carvalhoetal2013.pdf` (ignorato da Git), 11 pagine PDF; la pagina numerata **4** nell'articolo è pagina **5** del PDF. Le formule sono state controllate anche nella pagina renderizzata, oltre all'estrazione del testo.

Nella sezione **“Modelling players’ positional advantage during a rally”**, p. 4, eq. (1):

\[P(x,y)=(2d_{cl})^2+d_n^2.\]

`d_cl` è la distanza del giocatore dalla linea centrale del campo (componente laterale); `d_n` è la distanza dalla rete (componente longitudinale). Il fattore 2 è la ponderazione laterale 2:1 adottata dagli autori. Entrambe le distanze sono in metri, perciò `P` ha dimensione m². Valori più bassi sono geometricamente più favorevoli nel modello; le curve a valore uguale sono ellissi (p. 4, Figura 2 e testo).

Stessa sezione, p. 4, eq. (2):

\[PA=\big((2d_{cl,Pl1})^2+d_{n,Pl1}^2\big)-\big((2d_{cl,Pl2})^2+d_{n,Pl2}^2\big)=P_{Pl1}-P_{Pl2}.\]

Nel paper Pl1 è il giocatore vicino alla camera, Pl2 quello lontano (p. 3, “Data collection”). PA negativo indica vantaggio geometrico di Pl1, positivo di Pl2 (p. 5, “Results”). Per l'orientamento di ripresa assunto da TennisVision, P1 near e P2 far corrispondono a questa convenzione. Se cambia orientamento di camera, occorre verificare la corrispondenza prima di interpretare il segno.

Il paper ha digitalizzato **la proiezione sul terreno del punto medio fra i due piedi**, frame per frame a 25 Hz, convertita in coordinate metriche con 2D-DLT e filtrata a 6 Hz (p. 3, “Data capture”). Ha analizzato 27 scambi selezionati su terra battuta, partendo da posizioni dietro la baseline dopo servizio/risposta e cercando un *break shot* (p. 3, “Data collection”). La concordanza dei giudizi dei coach con il PA è stata valutata su 15 immagini (p. 5, “Data analysis”); ciò non calibra una probabilità di vincita. Il modello non include traiettoria della palla né tipo di colpo (p. 2, Introduzione). Gli errori di digitizzazione riportati nel paper (p. 5, “Reliability”) **non** sono trasferibili automaticamente alla pipeline YOLO.

**Adattamento TennisVision:** `d_cl=|x-10.97/2|`, `d_n=|y-23.77/2|` nel sistema di `tennisvision/geometry.py:15-28`, e differenza near-minus-far (`tennisvision/tactics/positional_advantage.py:16-74`). Questa è la traduzione delle distanze del paper nella convenzione del repository; usare il modello geometrico di larghezza doppio per il PA in singolare richiede una scelta dichiarata e analisi di sensibilità. Reachability, velocità, margini e target da rimbalzo sono **estensioni locali**, non formule o risultati attribuibili a Carvalho.

## Fattibilità e qualità dei dati

| Variabile richiesta dal PA | Disponibile in `tesi` | Sorgente | Affidabilità attuale | Modifiche necessarie |
|---|---|---|---|---|
| Posizione a terra Pl1 e Pl2, stesso frame | Sì, condizionata | `main.py:340-345`; `PlayerTracker.select_players`, `foot_point` | Media/ignota: box bottom-center è una proxy del punto fra i piedi; occlusioni e tagli | Annotare piede/punto di contatto e confrontare con riferimento manuale; provenienza osservato/interpolato ora esportata |
| Sistema metrico comune e rete/linea centrale | Sì | `COURT_MODEL_POINTS`, `CourtReference.from_keypoints/to_court` in `tennisvision/geometry.py:29-58,142-183,312-320` | Diagnostica del fit ora esportata, ma non misura l'errore reale; manca soglia QA per frame | Valutare errore indipendente, plausibilità geometrica e orientamento |
| `d_cl` e `d_n` di entrambi | Calcolati | `carvalho_position_score`, `tennisvision/tactics/positional_advantage.py:16-50` | Dipende dalle due righe precedenti | Esportare opzionalmente distanze e incertezza per audit |
| Score P e PA firmato | Sì | `carvalho_pa_index`, `extract_tactical_features` | Formula implementata; validità empirica non dimostrata | Validare su frame/scambi annotati, valutare segno e magnitudine |
| Tempo/ordine dei campioni | Sì, stimato da FPS | `features._timestamps`, `export.tactical_rows` | Adeguato per video costante; possibile drift su VFR | Verificare FPS/timestamp effettivi o dichiarare requisito CFR |
| Scambio baseline selezionato | No | Euristica pausa in `analytics.compute_stats`; `segment_ids_from_visibility` è solo per tagli camera | Bassa per uso scientifico | Introdurre `rally_id`, inizio/fine, esclusione servizio/risposta e qualità segmentazione |

La formula originale richiede solo le posizioni metriche simultanee dei due giocatori e riferimenti campo/rete. Palla, colpi e rimbalzi non sono variabili del PA, ma servono per segmentare e contestualizzare gli scambi. Il calcolo numerico è **fattibile ora**; un indicatore scientificamente credibile richiede prima verifica di omografia, punto dei piedi, identità e selezione degli scambi.

## Problemi e limiti riscontrati

1. **Punto giocatore diverso dal paper.** Il bottom-center del box può spostarsi rispetto alla proiezione del punto medio fra i piedi, specialmente con gambe divaricate, crop o occlusione. Non è misurato alcun errore su video reali.
2. **Omografia da validare.** RANSAC usa keypoint del campo e soglia 0,4 m, ma `main.py` non scarta frame in base a errore residuo, numero di inlier o incertezza della posizione proiettata. Il modello presume orientamento costante near/far e la proiezione di punti oltre le linee è un'estrapolazione.
3. **Identità e provenienza.** La selezione per metà campo può cambiare persona dopo un taglio o su video con cambio campo; il crop fallback usa ID sintetici. Il CSV ora distingue box rilevati e interpolati, ma non indica ancora se un rilevamento viene da full-frame o crop. `select_players` richiede che entrambi siano rilevati almeno una volta nel segmento, altrimenti restituisce un segmento vuoto.
4. **Scambi non modellati.** Un segmento di camera può includere più punti. `build_bounce_targets` prende il primo futuro rimbalzo nello stesso segmento anche se appartiene a un altro scambio (`tennisvision/tactics/features.py:116-166`); è una diagnostica retrospettiva e può associare un target irrilevante. Nessun PA è limitato automaticamente agli scambi baseline descritti nel paper.
5. **Stime di velocità duplicate.** `analytics.player_speeds` produce zero nei mancanti; `tactics.estimate_player_kinematics` produce NaN e richiede un intervallo intero valido. Le statistiche video e il CSV possono quindi differire. Le velocità pallina di `compute_stats` usano coordinate planarizzate ai colpi, mentre la palla può essere in aria: interpretarle con cautela.
6. **Qualità degli eventi ignota.** Colpi e rimbalzi sono euristici; `detect_bounces` interpola l'asse pixel sull'intero clip prima di cercare inversioni (`tennisvision/events.py:276-309`). Le stime dei target richiedono validazione evento per evento.
7. **Export incompleto per riproducibilità.** Il CSV ha frame/timestamp, provenienza box, confidenza e diagnostica del fit, ma non `rally_id`, hit/bounce ID, pesi/versioni modelli, parametri o revisione codice. `tactical_rows` materializza tutte le righe in memoria prima della scrittura (`tennisvision/tactics/export.py`).
8. **Cache poco isolata.** I nomi cache in `main.cached` non includono video, hash o versione dei pesi; riusare una directory su input diversi può restituire risultati errati. Inoltre i detector sono istanziati prima di leggere la cache, quindi servono comunque i pesi.
9. **Validazione mancante.** Nessun `.pt` o `.mp4` trovato nel workspace al momento dell'analisi; i 25 test passati sono sintetici/unitari. Nessun run completo, errore di proiezione o confronto con annotazioni umane è stato verificato.

## Architettura proposta e roadmap per priorità

**P0 — fissare protocollo e dati di riferimento.** Scegliere piccoli clip di scambi baseline, definire inclusione/esclusione coerente con Carvalho, annotare manualmente frame/tempi, punto a terra fra i piedi di entrambi, keypoint del campo, lato/identità e confini dello scambio. Salvare manifesto dataset, FPS, provenienza, permessi e split. Non cambiare la formula mentre si misura la qualità degli input.

**P1 — verificare coordinate comuni.** In `tennisvision/geometry.py` e `main.py`, registrare validità e diagnostica delle omografie (inlier, residui di riproiezione, stabilità temporale, orientamento); confrontare le coordinate metriche con punti annotati, vicino/lontano e oltre baseline. In `tennisvision/detect/players.py`, valutare bottom-center contro il punto medio dei piedi e introdurre un sostituto solo se migliora l'errore misurato. Propagare confidenza e provenienza osservato/interpolato.

**P2 — segmentare e selezionare scambi.** Aggiungere una struttura esplicita per `rally_id`, frame iniziale/finale, eventuale `break shot`, validità del segmento e identità persistente; integrare `tennisvision/events.py`, `main.py` e un nuovo modulo dedicato agli scambi. Consentire l'analisi di un intervallo specifico senza confondere tagli camera e confini di punto. Gestire mancanti con regole documentate, senza imputazione nascosta.

**P3 — consolidare la baseline PA già esistente.** Riutilizzare `tennisvision/tactics/positional_advantage.py` e `features.py`; non reimplementare le eq. (1)-(2). Applicare il PA solo ai frame con due posizioni attendibili dello stesso scambio. Esportare distanze, score individuali, PA firmato, validità, `rally_id`, frame/timestamp e qualità in `tennisvision/tactics/export.py`; annotare la convenzione P1/P2 e la larghezza usata. Considerare un grafico temporale per scambio, separato dalla probabilità di vittoria.

**P4 — validazione scientifica.** Confrontare coordinate e PA con annotazioni manuali e giudizi di esperti su scambi non usati per tuning. Riportare errore metrico per giocatore/lato/zona, coverage, continuità identità, concordanza del segno PA, sensibilità a keypoint e punto piede, e intervalli d'incertezza. Confrontare la baseline con semplici alternative dichiarate; non attribuirle a Carvalho. Riportare fallimenti e criteri di esclusione.

**P5 — estensioni opzionali.** Solo dopo P0–P4, valutare velocità, direzione, reachability e target da rimbalzo come **modelli separati**. Calibrare i parametri fisici, vincolare i target allo scambio, distinguere predizione causale da analisi retrospettiva. Eventuali modelli di probabilità del punto richiedono etichette di esito e una valutazione indipendente.

### Testing e validazione sperimentale

- Conservare i test unitari per formula, segno, simmetrie, NaN, gap, segmenti e CSV (`tests/test_tactics.py`); aggiungere casi di integrazione solo dove verificano rischi reali, non copie dell'implementazione.
- Usare almeno un clip annotato per test end-to-end con modelli e video reali: corrispondenza frame/righe, stabilità near/far, proiezione dei piedi, tagli camera, scambi multipli e mancanti.
- Separare dataset di sviluppo e validazione; registrare hash/versione di input, pesi, configurazione e commit. Misurare errori prima e dopo ogni modifica, con metriche per superficie e inquadratura se disponibili.
- Verificare sul video e sui dati esportati i casi di errore: omografia degenerata, giocatore assente, piedi occlusi, rimbalzo spurio, velocità irrealistica. Non sostituire i mancanti con zero senza flag.

## Stato di avanzamento

Una checkbox `[x]` significa soltanto che l'attività indicata è stata verificata nel perimetro scritto; i test unitari non attestano prestazioni sui video.

- [x] Verificati branch, merge-base, commit, diff contenutistico, working tree iniziale e fetch remoto.
- [x] Letto il PDF di Carvalho e controllate visivamente le eq. (1)-(2), p. 4.
- [x] Ricostruita dal codice la pipeline e mappati gli input richiesti dal PA.
- [x] Verificati 25 test unitari/sintetici con `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v` (18/11/2026).
- [x] Verificato che in `tesi` il calcolo PA e l'export CSV sono implementati e coperti da test sintetici.
- [x] Propagati nel risultato tattico e nel CSV provenienza della posizione, confidenza del box e diagnostica dell'omografia; verificati con test unitario rilevato/interpolato/mancante.
- [ ] Eseguire e documentare un run end-to-end con video e pesi reali.
- [ ] Preparare protocollo e dataset annotato di scambi baseline.
- [ ] Misurare errore omografia, posizione del giocatore e continuità dell'identità.
- [ ] Introdurre segmentazione esplicita degli scambi e provenienza/qualità dei dati.
- [ ] Validare PA su scambi reali e confrontarlo con valutazioni umane.
- [ ] Migliorare export e riproducibilità dell'esperimento.
- [ ] Calibrare e validare separatamente eventuali estensioni di reachability.

## Decisioni registrate e prossimi passi

1. **Decisione scientifica:** usare come baseline le eq. (1)-(2) di Carvalho, senza reinterpretarle come probabilità di vincita. Trattare reachability e velocità come estensioni separate.
2. **Decisione tecnica:** riutilizzare il modulo `tennisvision/tactics` già presente. La priorità è validare e qualificare i suoi input, poi aggiungere selezione degli scambi ed export riproducibile.
3. **Prossimo passo consigliato:** procurare un video campione e i tre pesi richiesti dalla CLI, definire un piccolo set di scambi annotati e misurare per primo l'errore delle posizioni metriche di entrambi i giocatori.

### Intervento successivo all'analisi iniziale

Su richiesta dell'utente si è anticipata la parte implementabile senza annotazioni della priorità P1. `main.py` passa box selezionati e omografie a `extract_tactical_features`; `tennisvision/tactics/features.py`, `models.py` ed `export.py` conservano ed esportano `position_source`, `player_detection_confidence`, `court_fit_keypoints`, `court_ransac_inliers` e `court_inlier_rmse_m`. Le posizioni interpolate sono riconosciute dalla confidenza NaN che `_interpolate_player_gaps` assegna ai box; una posizione valida senza metadati box è `unspecified`. Il residuo è calcolato sui keypoint smussati e sugli inlier RANSAC rispetto all'omografia finale: è diagnostica interna, non accuratezza validata. Nessuna soglia scarta ancora i frame o altera il PA. Verifica: 26 test unitari passati e `git diff --check` pulito. Il prossimo passo senza annotazioni è selezionare intervalli di frame/scambio e aggiungere un ID esplicito; la validazione empirica rimane aperta.

### Regole per le sessioni future

Prima di iniziare un'attività, leggere questo file, verificare checkbox e codice effettivo, evitare duplicazioni e scegliere il prossimo passo prioritario. Aggiornare questo piano dopo ogni intervento significativo: stato delle attività, decisioni architetturali/scientifiche, risultati dei test, limiti e prossimi passi. Segnare `[x]` solo dopo aver verificato il funzionamento nel perimetro dichiarato. Rispettare eventuali istruzioni `AGENTS.md` presenti e non sovrascriverle.
