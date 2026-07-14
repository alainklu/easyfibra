# Humanoid Avatar Module

Modulo avatar 3D open-source per umanoide interattivo su **Ubuntu x86** (monitor 40").

Genera un avatar animabile da **una singola foto**, lo controlla in tempo reale (espressioni + sguardo), sincronizza le labbra con il **TTS** e si collega all'orchestratore Python via **ZeroMQ**.

## Stack

- **GAGAvatar** — 3D Gaussian Splatting, ricostruzione one-shot ([MIT](https://github.com/xg-chu/GAGAvatar))
- **GAGAvatar_track** — tracking FLAME + eyeball pose
- **Wav2Lip** — lip-sync audio/video (`lipsync` / `wyn-wav2lip`)
- **ZeroMQ** — IPC con biometrico / TTS / orchestratore
- Backend **mock** incluso per sviluppo e CI senza GPU

Dettagli: [`docs/architecture.md`](docs/architecture.md)

## Quick start (mock, senza GPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# termina 1 — servizio avatar
python -m modules.avatar --config configs/avatar.yaml --no-display

# termina 2 — orchestratore demo
python -m orchestrator.main \
  --photo assets/demo_face.jpg \
  --identity demo \
  --audio assets/audio/demo_tts.wav
```

Oppure: `bash scripts/demo_local.sh`

## Produzione (GAGAvatar + Wav2Lip)

```bash
bash scripts/install_gagavatar.sh
# scarica i checkpoint ufficiali (vedi README upstream)
# poi in configs/avatar.yaml:
#   avatar.backend: gagavatar
#   lipsync.backend: lipsync
python -m modules.avatar --config configs/avatar.yaml
```

## API Python (in-process)

```python
from modules.avatar import AvatarService, load_config

svc = AvatarService(load_config())
svc.start(enable_display=False, enable_ipc=False)
svc.on_biometric_match("face.jpg", "cliente_01")
svc.speak("tts.wav")
svc.stop()
```

## Layout

```
modules/avatar/          # servizio, backend, lipsync, tracking, IPC, display
orchestrator/            # client ZMQ + demo
configs/avatar.yaml      # configurazione kiosk
docs/architecture.md     # architettura e contratto messaggi
scripts/                 # install GAGAvatar + demo locale
```

## Test

```bash
pip install -e ".[dev]"
pytest -q
```

## Licenza componenti

Questo repository: MIT.  
GAGAvatar: MIT. Wav2Lip: controllare la licenza del checkpoint usato in produzione.
