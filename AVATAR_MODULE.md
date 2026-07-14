# Modulo avatar umanoide

Questo modulo offre un piano di controllo locale per un avatar su Ubuntu x86_64:

- acquisisce una foto consensuale e crea una sessione avatar;
- invia espressione, posa, battito di ciglia, apertura bocca e sguardo in tempo reale via HTTP/WebSocket;
- genera audio offline con Piper e visemi con Rhubarb;
- espone un bridge ZeroMQ opzionale per Unity;
- accetta solo un riferimento opaco al sistema biometrico: non riceve né persiste embedding o immagini biometriche.

Il server è deliberatamente separato da `index.html`: l'applicazione corrente è una gestione IP
statica e non è il runtime corretto per dati facciali o streaming real-time.

## Avvio

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-avatar.txt
export PIPER_BIN=/percorso/piper
export PIPER_MODEL=/percorso/it_IT-voice.onnx
export RHUBARB_BIN=/percorso/rhubarb   # opzionale: fallback visemi incluso
./scripts/run-avatar-server.sh
```

L'API è su `http://127.0.0.1:8765`; la documentazione OpenAPI è su `/docs`.
Le immagini elaborate e i WAV restano nella directory locale `avatar-data/`. Configurare
volume cifrato, policy di retention e consenso prima di un impiego reale.

## Contratto di integrazione

1. `POST /v1/avatars/from-photo` come multipart (`image`, `consent=true`) crea una sessione.
2. `PUT /v1/sessions/{id}/control` riceve valori normalizzati per espressione, mandibola,
   occhi e posa testa.
3. `WS /v1/sessions/{id}/stream` propaga questi controlli al renderer a bassa latenza.
4. `POST /v1/sessions/{id}/speak` restituisce il WAV Piper e le cue visema.
5. `POST /v1/sessions/{id}/biometric-binding` collega unicamente una `subject_reference`
   già gestita dal vault biometrico.
6. `DELETE /v1/sessions/{id}` rimuove sessione, ritratto e manifest locale.

Per Unity si può pubblicare `control.model_dump()` con
`avatar_orchestrator.zmq_bridge.ZeroMQPublisher`; il topic è `avatar.control`.

## Rendering 3D Gaussian Splatting

Il contratto è renderer-neutral affinché un renderer Gaussian (Unity o nativo) possa applicare
gli stessi controlli. Con `AVATAR_RENDERER=gagavatar`, la risposta identifica il renderer
GAGAvatar; l'adapter di inferenza e i pesi devono però essere installati separatamente:
non sono inclusi e non viene simulata una ricostruzione 3D.

È una distinzione importante: **SplattingAvatar non soddisfa il requisito di uso commerciale
open-source**, perché il repository ufficiale è CC BY-NC-SA 4.0 e il software Gaussian
Splatting incluso è distribuito per ricerca/valutazione. GAGAvatar ha codice MIT, ma FLAME,
pesi, dataset e dipendenze vanno verificati separatamente prima della distribuzione. Perciò
questo repository non incorpora nessuno dei due.

Wav2Lip genera frame/video 2D e non è un controller di blendshape 3D real-time. Per un avatar
3D, Piper + timing fonemico/visemi pilotano jaw/mouth del renderer; Wav2Lip può restare un
adapter opzionale per un output video separato.

## Limiti intenzionali dell'MVP

- La foto è conservata come asset sorgente e manifest; non viene spacciata per una ricostruzione
  Gaussian 3D. Collegare un adapter GAGAvatar validato per produrre splat reali.
- Il fallback visemi è euristico; Rhubarb è raccomandato per timing audio reale.
- L'eye tracking produce i target normalizzati ricevuti dall'orchestratore/camera; la cattura
  webcam non è avviata automaticamente.
