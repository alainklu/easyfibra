# Modulo Avatar 3D per umanoide interattivo

Modulo avatar **100% open-source** per totem interattivo (Ubuntu x86_64,
monitor 40"): genera un avatar 3D animabile dalla foto del cliente, lo anima
in tempo reale (espressioni, testa, sguardo, lip-sync) e si integra con
l'orchestratore Python del sistema via ZeroMQ.

## Architettura

```
                        ┌─────────────────────────────────────────────┐
                        │              MODULO AVATAR                  │
 ┌──────────────┐ REQ/REP (5590)                                      │
 │              │ ────────────►  CommServer ──► AvatarEngine          │
 │ ORCHESTRATORE│ PUB/SUB (5591)     │              │                 │
 │   PYTHON     │ ◄────────────  eventi/stato       │                 │
 │              │                                   ▼                 │
 │  ┌─────────┐ │ PUSH/PULL (5592)             Animator ◄── FaceTracker (webcam)
 │  │   TTS   │─┼─────────────►  VisemeMapper ────┘  │      MediaPipe/OpenCV
 │  └─────────┘ │  stream PCM    (lip-sync RT)       ▼                 │
 │  ┌─────────┐ │                              Renderer               │
 │  │BIOMETRIA│◄┼── person_detected/lost    GAGAvatar 3DGS (GPU)      │
 │  └─────────┘ │                            o Billboard 2.5D (CPU)   │
 └──────────────┘                                   │                 │
                                                    ▼                 │
                                             Display fullscreen 40"   │
                        └─────────────────────────────────────────────┘
```

Scelta implementativa: **Python puro** (niente Unity). Il rendering 3D
Gaussian Splatting di GAGAvatar gira gia in PyTorch/CUDA e produce frame
numpy: aggiungere Unity introdurrebbe solo un hop in piu senza benefici.
Il protocollo resta comunque ZeroMQ, quindi un eventuale front-end Unity
puo essere aggiunto in seguito sottoscrivendo il canale eventi.

## Componenti open-source

| Funzione | Componente | Licenza |
|---|---|---|
| Avatar 3D one-shot da foto | [GAGAvatar](https://github.com/xg-chu/GAGAvatar) (NeurIPS 2024, 3D Gaussian Splatting) | MIT (checkpoint: licenza propria; FLAME: registrazione) |
| Tracking volto/espressioni | [MediaPipe Face Landmarker](https://developers.google.com/mediapipe) | Apache-2.0 |
| Lip-sync real-time | `VisemeMapper` interno (analisi spettrale PCM) | questo repo |
| Lip-sync offline HQ | [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) | accademica non-commerciale (vedi nota) |
| TTS consigliato | [Piper](https://github.com/rhasspy/piper) (voci italiane) | MIT |
| Comunicazione | [ZeroMQ / pyzmq](https://zeromq.org/) | LGPL/BSD |
| Video I/O e fallback | OpenCV | Apache-2.0 |

> **Nota Wav2Lip**: il checkpoint originale ha licenza non-commerciale. Nel
> loop live NON serve (il lip-sync real-time e fatto dal `VisemeMapper`);
> Wav2Lip e opzionale, solo per clip promozionali offline. Valutare la
> licenza prima dell'uso commerciale.
>
> **Nota GAGAvatar/FLAME**: il codice e MIT ma dipende dal modello FLAME,
> che richiede registrazione su https://flame.is.tue.mpg.de/ e ha condizioni
> d'uso proprie. In assenza dei checkpoint il modulo degrada automaticamente
> al renderer `billboard` (2.5D, solo CPU), utile per sviluppo e demo.

## Struttura del codice

```
avatar_module/
├── config.py                 # dataclass di configurazione + YAML
├── state.py                  # AvatarState: blendshape ARKit, head pose, gaze
├── engine.py                 # loop principale: anima -> renderizza -> mostra
├── generation/generator.py   # one-shot: foto -> bundle avatar (GAGAvatar/billboard)
├── animation/
│   ├── face_tracker.py       # webcam -> posizione persona + blendshape utente
│   ├── idle.py               # blink, micro-movimenti, saccadi
│   └── animator.py           # fusione: espressioni + idle + tracking + visemi
├── lipsync/
│   ├── visemes.py            # PCM -> blendshape bocca (real-time, CPU)
│   └── wav2lip.py            # adapter Wav2Lip (offline, opzionale)
├── rendering/
│   ├── gaussian.py           # GAGAvatar 3DGS (GPU): ARKit -> FLAME -> frame
│   ├── billboard.py          # fallback 2.5D senza GPU
│   └── display.py            # finestra fullscreen sul monitor 40"
├── comm/
│   ├── protocol.py           # schema messaggi ZeroMQ (comandi/eventi/audio)
│   └── server.py             # REP comandi, PUB eventi, PULL audio
└── integration/
    ├── client.py             # AvatarClient per l'orchestratore
    ├── tts_bridge.py         # TTS (Piper/stream PCM/WAV) -> lip-sync
    └── biometric_bridge.py   # riconoscimento persona <-> avatar personale
```

## Installazione (Ubuntu x86_64)

```bash
bash scripts/install.sh          # apt + venv + pip + PyTorch (CUDA se presente)
bash scripts/download_models.sh  # MediaPipe, GAGAvatar, Wav2Lip (vedi note licenze)
```

Requisiti hardware per il rendering Gaussian: GPU NVIDIA (RTX 3060 o
superiore consigliata) con driver CUDA. Senza GPU il modulo funziona con il
renderer billboard.

## Uso

```bash
# 1. Genera l'avatar dalla foto del cliente (o dalla telecamera)
python scripts/generate_avatar.py --image foto_cliente.jpg --avatar-id cliente_042
python scripts/generate_avatar.py --from-camera --avatar-id cliente_042

# 2. Avvia il modulo (fullscreen sul monitor, server ZeroMQ attivo)
python scripts/run_avatar.py --avatar-id cliente_042 --config config/avatar.yaml

# 3. Dall'orchestratore (o per prova, la demo)
python scripts/demo_client.py
```

### API per l'orchestratore

```python
from avatar_module.integration import AvatarClient, TTSBridge, BiometricBridge

with AvatarClient() as avatar:
    # Generazione/caricamento
    avatar.generate_from_camera(avatar_id="cliente_042")   # o generate_from_image(...)

    # Espressioni e movimenti in tempo reale
    avatar.set_expression("happy")        # neutral/happy/sad/surprised/angry/thinking/listening
    avatar.set_blendshapes({"jawOpen": 0.3, "browInnerUp": 0.5})   # controllo fine ARKit
    avatar.set_head_pose(yaw=15, pitch=-5)   # gradi; None = torna al tracking automatico
    avatar.set_gaze(x=0.3, y=0.0)            # -1..1; None = automatico

    # Lip-sync con il TTS (stream PCM mentre sintetizza)
    bridge = TTSBridge(avatar)
    bridge.say_with_piper("Benvenuto! Come posso aiutarti?", model="it_IT-riccardo-x_low")
    # oppure: bridge.say_wav("annuncio.wav") / bridge.say_streaming(chunks, sample_rate)

    # Integrazione biometrica
    bio = BiometricBridge(avatar)
    bio.watch_presence(on_detected=avvia_identificazione)   # eventi dal tracker
    bio.on_person_identified("042", photo_path="db/042.jpg")  # carica/genera avatar personale
```

### Eventi pubblicati (PUB, porta 5591)

| Topic | Quando |
|---|---|
| `state` | snapshot periodico dello stato (10 Hz) |
| `person_detected` / `person_lost` | il tracker vede/perde una persona |
| `avatar_loaded` | nuovo avatar attivo |
| `speech_start` / `speech_end` | inizio/fine lip-sync |
| `shutdown` | il modulo si sta spegnendo |

## Comportamenti automatici

- **Segue la persona**: la testa dell'avatar ruota verso l'utente rilevato
  dalla webcam (`animation.follow_person`); lo sguardo lo segue con dinamica
  piu rapida (`animation.eye_tracking`).
- **Idle**: battito di ciglia casuale, micro-oscillazioni della testa e
  micro-saccadi quando non ci sono comandi.
- **Lip-sync**: i visemi calcolati dallo stream PCM del TTS hanno priorita
  sui canali bocca mentre l'avatar parla; le altre espressioni (sorriso,
  sopracciglia) restano attive.
- **Degradazione controllata**: senza GPU/checkpoint -> renderer billboard;
  senza MediaPipe -> rilevamento volto OpenCV (niente mirroring espressioni);
  senza webcam -> solo idle e comandi manuali.

## Test

```bash
pytest tests/ -v
```
