# Architettura del modulo avatar

## Requisiti e vincoli

- Ubuntu x86, monitor 40" (tipicamente 4K, vedi `DisplayConfig`).
- 100% open-source (nessuna dipendenza da SDK/servizi proprietari).
- Avatar 3D animabile generato da **una singola immagine**.
- Controllo in tempo reale di espressioni e movimenti (head-pose, gaze).
- Integrazione con riconoscimento biometrico e TTS del sistema.

## Diagramma dei componenti

```mermaid
flowchart LR
    subgraph Sistema["Orchestratore / sistema umanoide"]
        BIO[Riconoscimento biometrico]
        TTS[TTS]
        ORCH[Orchestratore / logica di dialogo]
    end

    subgraph AvatarEngine["avatar_engine (Python)"]
        CAM[capture.CameraCapture]
        GEN[generation.* one-shot da foto]
        HP[animation.HeadPoseEstimator + FollowController]
        GZ[animation.GazeEstimator + GazeController]
        EXP[animation.ExpressionController]
        LIP[lipsync.RealtimeVisemeLipsync]
        STATE[animation.AvatarState]
        PIPE[pipeline.AvatarPipeline]
        TRANSPORT[transport.zmq_bus]
    end

    subgraph Renderer["Renderer (esterno al processo Python)"]
        UNITY[Plugin Unity + 3D Gaussian Splatting]
        PYREND[rendering.PythonGaussianSplatRenderer]
    end

    CAM --> HP
    CAM --> GZ
    CAM --> GEN
    BIO -- ZMQ SUB --> ORCH
    ORCH -- BiometricIdentity --> PIPE
    TTS -- ZMQ SUB audio chunk --> PIPE
    HP --> STATE
    GZ --> STATE
    EXP --> STATE
    LIP --> STATE
    STATE --> PIPE
    PIPE -- ZMQ PUB avatar/state --> TRANSPORT
    PIPE -- ZMQ PUB avatar/control --> TRANSPORT
    TRANSPORT --> UNITY
    TRANSPORT --> PYREND
    GEN -- AvatarAsset --> PIPE
```

## Flusso dati principale (loop di animazione)

`AvatarPipeline.tick()` (chiamato a `animation.control_hz`, default 60 Hz,
da `_run_loop` in un thread dedicato) esegue, ad ogni frame:

1. **TTS**: consuma un chunk audio (se disponibile) da `tts_source`, lo passa
   al backend di lipsync realtime -> aggiorna `mouth_open`. Se non arriva
   audio per >500ms, la bocca torna a riposo (vedi `is_speaking_at`).
2. **Biometria**: consuma un evento di identificazione (se disponibile) da
   `biometric_source` -> aggiorna il target dello sguardo e, se la persona e'
   nota, richiama il callback `on_person_recognized` per eventualmente
   cambiare l'avatar caricato.
3. **Head-pose / gaze**: se configurata una camera + stimatori, legge un
   frame e stima la posa della testa e la direzione dello sguardo della
   persona; altrimenti usa l'eventuale target esplicito (`set_gaze_target`,
   tipicamente dal modulo biometrico) o torna alla posa neutra.
4. **Smoothing**: applica il filtro One-Euro (`animation.filters`) a
   pose/gaze per evitare jitter, poi applica i limiti di escursione
   configurati (`max_yaw_deg`, ecc.) per movimenti naturali.
5. **Espressioni**: avanza le transizioni in corso (`ExpressionController`,
   easing smoothstep) per cambi di espressione fluidi.
6. **Pubblicazione**: compone un `AvatarStateMessage` e lo invia al renderer
   (`RendererBackend.push_state`), che nella configurazione di default lo
   pubblica sul bus ZeroMQ (`avatar/state`) per un consumo esterno (Unity)
   o direttamente ad un renderer Python in-process.

## Perche' non "Wav2Lip per tutto"

Wav2Lip (e i wrapper citati nel brief, `wyn-wav2lip`/`lipsync`) generano un
video sincronizzato a partire da **un'intera clip audio** gia' disponibile:
il modello lavora frame-by-frame su una finestra temporale del video/audio
completo, non e' pensato per consumare audio a chunk in tempo reale con
latenza da dialogo (tipicamente <100-200ms accettabili in un'interazione
vocale). Per questo:

- Il **dialogo interattivo** usa `RealtimeVisemeLipsync`: guida `mouth_open`
  dall'ampiezza RMS del chunk audio TTS corrente, con un filtro One-Euro
  "aggressivo" (min_cutoff/beta alti) per restare reattivo. Non e' un
  lipsync fonetico fine (non distingue "o" da "m"), ma e' l'unica opzione a
  bassa latenza compatibile con un avatar Gaussian Splatting animato via
  blendshape/3DMM.
- **Contenuti pre-registrati** (video di benvenuto, messaggi promozionali)
  possono usare `Wav2LipBackend.render_offline` per un lipsync fonetico
  accurato, dove la latenza non e' un vincolo.

Se in futuro si vuole un lipsync realtime piu' accurato, la strada aperta
dall'architettura e' sostituire `RealtimeLipsyncBackend` con un modello
audio-to-viseme leggero e causale (es. un piccolo modello ricorrente
addestrato su feature MFCC), mantenendo la stessa interfaccia
`process_chunk(samples, timestamp) -> mouth_open`.

## Generazione avatar da singola immagine (GAGAvatar)

`avatar_engine.generation.gagavatar_backend.GAGAvatarBackend` invoca
`inference.py` del repo GAGAvatar clonato (vedi `scripts/setup_gagavatar.sh`)
come sottoprocesso, passando l'immagine acquisita dalla telecamera
(`capture.capture_enrollment_photo`, che attende un volto stabile e
sufficientemente grande prima di scattare). L'output e' un bundle di
Gaussian Splat 3D + parametri 3DMM, sufficiente a:

- renderizzare l'avatar da qualunque punto di vista (rendering "real-time
  reenactment" citato nel paper);
- guidarne le espressioni tramite i coefficienti 3DMM (mappati sulle
  blendshape standard di `animation.state.STANDARD_EXPRESSIONS` lato
  renderer).

Per una qualita' superiore (a costo di richiedere un breve video invece di
una foto), `SplattingAvatarBackend` offre lo stesso contratto
(`AvatarGeneratorBackend`) addestrando l'avatar da una clip monoculare.

## Rendering: Unity via ZeroMQ oppure Python puro

Il modulo Python **non fa assunzioni sul motore di rendering**: espone lo
stato dell'avatar sul bus ZeroMQ (`avatar/state`, alta frequenza) e i comandi
di controllo (`avatar/control`, es. `load_avatar`) in un formato JSON
indipendente dal linguaggio (vedi `transport/protocol.py`).

- **Con Unity**: un plugin C#/NetMQ lato Unity si sottoscrive a
  `avatar/state`/`avatar/control`, carica il bundle Gaussian Splat (es. con un
  package Unity per 3DGS come UnityGaussianSplatting) e applica pose/gaze/
  blendshape/apertura bocca ad ogni frame. Il plugin Unity non e' incluso in
  questo repo Python (fuori scope), ma il protocollo e i topic sono
  documentati e stabili in `transport/protocol.py`.
- **Python puro**: `rendering.PythonGaussianSplatRenderer` fornisce:
  - una modalita' `placeholder` (default, CPU-only, OpenCV) che disegna una
    rappresentazione 2D stilizzata pilotata dallo stesso stato, utile per
    sviluppo/test/CI senza GPU dedicata al rendering;
  - un punto di estensione (`mode="gsplat"`) per collegare una vera
    rasterizzazione 3D Gaussian Splatting via la libreria `gsplat` quando si
    dispone di GPU + asset `.ply` reali (metodo `_render_gsplat_frame`,
    volutamente lasciato come `NotImplementedError` da completare con
    hardware reale: la logica di composizione/stato e' gia' pronta, manca
    solo il collegamento al kernel di rasterizzazione differenziabile).

## Considerazioni per il monitor 40"

`DisplayConfig` modella risoluzione e target FPS del pannello. Note pratiche:

- A 4K (3840x2160) il costo di rasterizzazione dei Gaussian Splat scala con
  il numero di pixel: privilegiare GPU con VRAM adeguata (>=8GB consigliati)
  per mantenere 60 FPS con splat count elevato (volto ad alta fedelta').
  I benchmark citati nel brief (>300 FPS SplattingAvatar) sono su risoluzioni
  di rendering piu' basse tipiche dei paper: validare sempre a 4K reale.
- Il renderer placeholder Python lavora su un canvas logico piu' piccolo
  (512px) e fa upscaling nearest-neighbor solo in output, per restare
  leggero in CPU quando usato come fallback/debug su hardware senza GPU
  dedicata al rendering.

## Modello a thread

- `AvatarPipeline._run_loop` gira in un thread daemon dedicato a
  `animation.control_hz` (default 60Hz), aggiorna `AvatarState` sotto lock
  (`_state_lock`) e pubblica lo stato.
- I socket ZeroMQ (`transport.zmq_bus`) non sono thread-safe tra thread
  diversi per lo stesso socket: ogni componente (pipeline, renderer bridge,
  client TTS/biometrico) crea e usa i propri socket nel proprio thread.
- Le chiamate esterne (`set_expression`, `set_gaze_target`,
  `process_tts_audio_chunk`, `handle_biometric_identity`) sono pensate per
  essere invocate da altri thread dell'orchestratore in modo sicuro: le
  scritture sullo stato condiviso sono protette da `_state_lock`.

## Estensioni future

- Sostituire il renderer placeholder con un vero motore 3DGS (`gsplat`) per
  chi non vuole/puo' usare Unity.
- Aggiungere un backend di lipsync realtime piu' accurato (viseme fonetici)
  mantenendo l'interfaccia `RealtimeLipsyncBackend`.
- Aggiungere blendshape guidate direttamente dal modello di espressioni di
  MediaPipe FaceLandmarker (che gia' calcola 52 blendshape ARKit-like) per un
  "mirroring" delle espressioni dell'operatore/cliente, oltre alle
  espressioni pilotate dalla logica di dialogo.
