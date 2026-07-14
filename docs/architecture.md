# Architettura modulo avatar 3D

## Obiettivo

Modulo **100% open-source** per kiosk Ubuntu x86 (monitor ~40") che:

1. genera un avatar 3D animabile da **una sola foto** (telecamera / biometrico)
2. lo anima in tempo reale (espressioni, sguardo, reenactment)
3. sincronizza le labbra con l'audio **TTS**
4. si integra con l'**orchestratore Python** via ZeroMQ

## Scelta stack

| Componente | Scelta | Motivo |
|---|---|---|
| Ricostruzione 3D | **GAGAvatar** (NeurIPS 2024, MIT) | One-shot 3DGS, real-time reenactment, prior 3DMM/FLAME |
| Tracking | **GAGAvatar_track** | Parametri FLAME + **eyeball pose** |
| Lip-sync | **Wav2Lip** (`lipsync` / `wyn-wav2lip`) | Audio TTS → video parlante, CPU/CUDA |
| IPC | **ZeroMQ** | Leggero, adatto a processi Python locali |
| Runtime dev/CI | backend **mock** | Nessun peso GPU richiesto |

**Non usati come path primario**

- `python_avatars` — SVG 2D, fuori scope 3D
- SplattingAvatar — richiede training da video, non one-shot da foto
- Unity — opzionale; il path di default è **Python puro**

## Flusso runtime

```
Telecamera ──► Biometrico ──► orchestratore ──ZMQ REP──► AvatarService
                                      │                      │
                                      │                      ├─ GAGAvatar (3DGS)
TTS ──audio.wav───────────────────────┘                      ├─ Wav2Lip
                                                             ├─ EyeTracker / FaceDriver
                                                             └─ KioskDisplay (fullscreen)
                                      ▲
                                      └── ZMQ PUB (eventi: ready, created, speech_*)
```

## Comandi IPC

| Command | Payload | Effetto |
|---|---|---|
| `create_from_photo` | `photo_path`, `identity_id` | One-shot avatar |
| `load_identity` | `identity_id` | Ricarica artefatti |
| `set_expression` | jaw/smile/brow/blink… | Controllo 3DMM |
| `set_gaze` | yaw, pitch, open | Tracking oculare |
| `drive_frame` | `image_path` | Reenactment da camera |
| `speak_audio` | `audio_path` | Lip-sync TTS |
| `stop_speech` / `idle` | — | Ritorno idle |
| `ping` / `shutdown` | — | Health / stop |

## Integrazione biometrico

```python
from orchestrator.avatar_client import AvatarClient

with AvatarClient() as avatar:
    avatar.on_biometric_match(face_crop_path, identity_id)
```

Se l'identità esiste già in `assets/avatars/<id>/` viene ricaricata; altrimenti si crea da foto.

## Integrazione TTS

```python
avatar.on_tts_audio("/tmp/tts_out.wav")
```

Il servizio genera il video lip-sync e aggiorna l'espressione (jaw) durante il parlato.

## Deploy kiosk 40"

1. Ubuntu x86 + NVIDIA GPU consigliata (GAGAvatar ~67 FPS su A100; mock OK per smoke test)
2. `pip install -r requirements.txt`
3. `bash scripts/install_gagavatar.sh` + pesi ufficiali
4. `configs/avatar.yaml` → `backend: gagavatar`, `fullscreen: true`, risoluzione monitor
5. `python -m modules.avatar --config configs/avatar.yaml`
