# avatar-engine

Modulo avatar 3D real-time per umanoidi interattivi, **100% open-source**,
pensato per l'esecuzione su **Ubuntu x86** con monitor da 40" e per
l'integrazione con l'orchestratore Python del sistema (riconoscimento
biometrico + TTS).

## Cosa fa

1. Genera un avatar 3D animabile a partire da **una singola foto** del
   cliente (presa dalla telecamera), con `avatar_engine.generation`.
2. Anima l'avatar in tempo reale: la testa "segue" la persona (head-pose
   tracking) e lo sguardo la fissa (eye/gaze tracking), con
   `avatar_engine.animation`.
3. Sincronizza le labbra con l'audio TTS del sistema, in tempo reale,
   con `avatar_engine.lipsync`.
4. Comunica con un renderer esterno (Unity) via ZeroMQ, oppure con un
   renderer Python puro incluso, con `avatar_engine.rendering` +
   `avatar_engine.transport`.
5. Si integra con il modulo di riconoscimento biometrico e con il TTS del
   sistema tramite interfacce dedicate, con `avatar_engine.integrations`.
6. E' orchestrato da `avatar_engine.pipeline.AvatarPipeline`, il punto di
   ingresso pensato per essere pilotato dall'orchestratore Python del
   sistema.

## Perche' questa architettura (rispetto alle opzioni valutate)

| Componente | Scelta | Motivazione |
|---|---|---|
| Avatar 3D one-shot da foto | **GAGAvatar** (adapter) | Unico tra le opzioni valutate a fare ricostruzione 3D Gaussian *one-shot* da singola immagine con priors 3DMM per il controllo delle espressioni - esattamente il requisito "avatar da una foto del cliente". |
| Avatar da video (opzionale, qualita' superiore) | **SplattingAvatar** (adapter) | Se si puo' registrare un breve video del cliente invece di una singola foto, offre fotorealismo e FPS piu' alti (>300 FPS desktop); usato come alternativa quando la qualita' one-shot di GAGAvatar non basta. |
| Lipsync realtime (dialogo interattivo) | **Viseme realtime (ampiezza audio + One-Euro)**, implementazione propria | Wav2Lip lavora frame-by-frame su una clip audio/video *completa*: non e' adatto ad audio TTS in streaming con latenza da dialogo. La nostra pipeline realtime e' l'unica opzione a bassa latenza compatibile con un 3D Gaussian avatar animato via blendshape. |
| Lipsync offline (contenuti pre-registrati) | **Wav2Lip** (adapter, via pacchetto pip `lipsync` o repo upstream) | Per video di benvenuto/annunci pre-registrati dove la qualita' conta piu' della latenza. |
| Trasporto Python <-> renderer | **ZeroMQ (PUB/SUB + PUSH/PULL)** | Basso overhead, indipendente dal linguaggio (compatibile sia con un plugin Unity C# sia con un renderer Python puro), nessun server esterno da gestire. |
| `axis-foundry` | **Non usato** | Nessuna evidenza di un progetto open-source reale con questo nome nell'ecosistema 3D avatar; il brief lo cita senza un link verificabile. Se si tratta di uno strumento interno/proprietario, va valutato separatamente e con licenza chiara prima dell'adozione (requisito: 100% open-source). |
| `python_avatars` | **Non usato** | Genera avatar 2D SVG stilizzati (stile "cartoon"), non un modello 3D animabile: non soddisfa il requisito di avatar 3D Gaussian Splatting da foto reale. |

## Struttura del package

```
avatar_engine/
  capture/        acquisizione foto/volto dalla telecamera
  generation/      backend di generazione avatar 3D (mock, GAGAvatar, SplattingAvatar)
  animation/       stato avatar, filtri di smoothing, head-pose "follow", gaze, espressioni
  lipsync/         lipsync realtime (viseme) + offline (Wav2Lip)
  integrations/    client verso TTS e riconoscimento biometrico del sistema
  transport/       protocollo messaggi + bus ZeroMQ (Python <-> Unity/renderer)
  rendering/       bridge Unity via ZMQ + renderer Python puro (placeholder/gsplat)
  pipeline.py      AvatarPipeline: punto di ingresso per l'orchestratore
  cli.py           interfaccia a riga di comando (enroll, run, demo)
scripts/           setup GAGAvatar/SplattingAvatar/Wav2Lip, systemd unit, download modelli
examples/          esempio di integrazione con un orchestratore
tests/             suite pytest (logica pura, ZMQ, pipeline - senza richiedere GPU/camera)
```

Per i dettagli di ogni componente e delle scelte di design, vedi
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Installazione

Requisiti di sistema (Ubuntu x86, testato su Ubuntu 24.04):

```bash
sudo apt-get install -y libegl1 libgl1 libglib2.0-0   # richiesti da MediaPipe (head-pose/eye tracking)
```

Installazione del package Python (ambiente virtuale consigliato):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[vision,audio,dev]"          # CPU-only / senza generazione 3D reale (backend mock)
# oppure, per i backend di generazione/lipsync pesanti (GPU):
pip install -r requirements-heavy.txt
scripts/setup_gagavatar.sh                    # clona GAGAvatar + istruzioni per i pesi
scripts/setup_wav2lip.sh                      # clona Wav2Lip (opzionale, solo lipsync offline)
scripts/download_mediapipe_models.sh          # modello FaceLandmarker per head-pose/gaze tracking
```

## Uso rapido

```bash
# Demo locale, nessuna telecamera/GPU richiesta (renderer Python puro placeholder)
avatar-engine demo --seconds 10 --output demo.mp4

# Genera un avatar da una foto statica (backend mock, per test rapidi)
avatar-engine enroll --image cliente.jpg --backend mock

# Genera un avatar da una foto statica con GAGAvatar (richiede GPU + pesi)
avatar-engine enroll --image cliente.jpg --backend gagavatar \
    --gagavatar-repo third_party/GAGAvatar --gagavatar-checkpoint models/gagavatar_ckpt.pt

# Genera un avatar acquisendo dalla telecamera del sistema
avatar-engine enroll-camera --backend gagavatar \
    --gagavatar-repo third_party/GAGAvatar --gagavatar-checkpoint models/gagavatar_ckpt.pt

# Avvia il loop di animazione realtime completo (camera, tracking, bus ZMQ verso Unity)
avatar-engine --config config.example.json run
```

Vedi [`examples/example_orchestrator_integration.py`](examples/example_orchestrator_integration.py)
per un esempio completo di integrazione con un orchestratore (enrollment,
TTS audio streaming, eventi biometrici, espressioni).

## Uso programmatico (dall'orchestratore)

```python
from avatar_engine.config import AvatarEngineConfig
from avatar_engine.pipeline import AvatarPipeline

pipeline = AvatarPipeline(AvatarEngineConfig.load("config.json"))
pipeline.start()

# Enrollment da foto del cliente
asset = pipeline.enroll_from_camera()

# Controllo espressioni (es. dalla logica di dialogo)
pipeline.set_expression("happy", 0.8)

# Lipsync da audio TTS (es. dal modulo TTS del sistema, chunk per chunk)
pipeline.process_tts_audio_chunk(chunk)

# Sguardo verso la persona (es. dal modulo di riconoscimento biometrico)
pipeline.set_gaze_target(x=0.3, y=0.0)

pipeline.close()
```

## Test

```bash
pip install -e ".[dev]"
pytest
```

La suite di test (87 test) copre protocollo/trasporto ZMQ, filtri di
smoothing, stato dell'avatar, head-pose/gaze tracking (funzioni pure),
controller delle espressioni, lipsync realtime, generazione (mock),
rendering (placeholder Python + bridge Unity via ZMQ), integrazioni
TTS/biometriche e l'intera `AvatarPipeline` con componenti mockate: **non
richiede una GPU, una telecamera fisica o i pesi dei modelli** (GAGAvatar,
Wav2Lip) per essere eseguita, mentre valida comunque MediaPipe/OpenCV se le
dipendenze `vision` sono installate.

## Licenza e componenti open-source

Questo modulo e' concepito per rimanere **100% open-source**: tutte le
librerie usate (PyZMQ, MediaPipe, OpenCV, NumPy, GAGAvatar, SplattingAvatar,
Wav2Lip) sono open-source. GAGAvatar/SplattingAvatar/Wav2Lip non sono
vendorizzati in questo repo (licenze e pesi separati, vedi i rispettivi
repository upstream) ma integrati come processi esterni tramite gli adapter
in `avatar_engine.generation`/`avatar_engine.lipsync` e gli script in
`scripts/`.
