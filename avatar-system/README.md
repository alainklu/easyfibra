# Sistema avatar interattivo

Questa cartella è una base eseguibile per le due alternative richieste. L'applicazione EasyFibra esistente non viene modificata.

## Architettura condivisa

```text
4K camera ──> VisionProvider ─┐
microfono ──> ASR/dialogo ────┼──> Python AvatarOrchestrator ──> renderer 2D o bridge Unity
touch/NFC ──> UI gateway ─────┤                │
biometria* ─> Identity service ┘                └──> ESP32 Ethernet (REST/MQTT)
                                                        └──> attuatori
```

L'orchestratore è l'unica fonte degli stati `IDLE`, `DETECTING`, `WATCHING`,
`INTERACTING`, `SPEAKING`. Pubblica comandi JSON (`gaze`, `state`, `viseme`,
`identity`) e non contiene driver hardware. I processi periferici devono
riconnettersi e inoltrare eventi con timestamp. Per ESP32 usare MQTT su VLAN
dedicata con credenziali e TLS (oppure HTTPS autenticato); non esporre il bridge
Unity TCP, che in demo ascolta solo `127.0.0.1`.

\* Il riconoscimento biometrico deve essere opt-in, con base giuridica,
informativa, conservazione minima e una modalità pienamente utilizzabile senza
biometria. Il renderer riceve soltanto un alias deciso dal servizio identità,
mai embedding o immagini facciali.

## Soluzione 1 — PyGame 2D

`pygame_2d/main.py` disegna un volto a 1920×1080, segue mouse/camera tramite
il comando `gaze`, mostra le quattro emozioni e anima la bocca con i campioni
`viseme`. Spazio avvia una frase demo; Esc chiude.

```bash
cd avatar-system
python -m venv .venv && . .venv/bin/activate
pip install -r pygame_2d/requirements.txt
python -m pygame_2d.main
```

Per produzione, sostituire `DemoVision` con MediaPipe/OpenCV e tracker ID,
`DemoTts` con Piper/servizio TTS che restituisce visemi o allineamento fonemico,
e collegare l'output audio. Il touch POS viene letto da SDL come mouse; gli
eventi NFC/stampa devono essere esposti da un piccolo gateway locale e inviati
all'orchestratore.

**Vantaggi:** avvio rapido, un solo runtime Python, basso consumo GPU, facile
da distribuire su Ubuntu x86. **Limiti:** espressività e lip-sync meno credibili,
asset 2D da disegnare/animare, rendering non adatto a personaggi realistici.

## Soluzione 2 — Unity 3D + bridge Python

`unity_3d/python_bridge/server.py` è il processo Python autorevole: invia
JSON-lines sul loopback TCP 8765. `AvatarBridge.cs` si connette a quel bridge,
ruota il modello e guida il blend shape della mandibola. Creare un progetto
Unity 2022 LTS/Unity 6 3D URP, copiare lo script in `Assets/Scripts`, aggiungerlo
al GameObject radice del prefab e assegnare `SkinnedMeshRenderer face`.

```bash
cd avatar-system
python unity_3d/python_bridge/server.py
# quindi avvia il progetto Unity in modalità 1920x1080 fullscreen
```

Nel modello finale mappare i blend shape ARKit/OVR o un `Animator` ai parametri
`emotion` e agli stati. Per il lip-sync professionale, inviare visemi fonemici
dal TTS (non solo `openness`) e mappare AA/EE/IH/oh/ou alle blend shape.

**Vantaggi:** qualità visiva, illuminazione, espressioni e animazioni
professionali; pipeline asset standard. **Limiti:** GPU e pipeline Unity,
build più pesante, coordinamento di due processi, più lavoro su rig/asset.

## Installazione e configurazione Ubuntu

- Ubuntu x86_64, GPU con driver aggiornato; impostare il monitor principale a
  1920×1080 e disabilitare screen lock durante l'esercizio.
- Python 3.11+ per orchestratore e PyGame. Unity LTS per la variante 3D.
- Camera: servizio OpenCV/GStreamer a risoluzione inferiore per detection e
  4K solo se necessario per enrollment esplicito.
- Audio: PulseAudio/PipeWire, microfono e casse selezionati in configurazione.
- Rete: switch PoE, IP statico/DHCP reservation per ESP32 e separazione VLAN.

Esempio di configurazione da mantenere fuori da Git:

```yaml
camera: {device: /dev/video0, detection_width: 1280}
esp32: {mqtt_url: "mqtts://esp32-gateway.local:8883"}
touch: {enabled: true}
biometrics: {enabled: false, consent_required: true}
```

## Contratto dei moduli ed esempio d'uso

```python
from orchestrator import AvatarOrchestrator, DemoTts
from shared.protocol import Emotion

outbound = []
avatar = AvatarOrchestrator(outbound.append)
await avatar.say("Benvenuta, Anna", DemoTts(), Emotion.HAPPY)
```

I comandi sono dataclass serializzabili definiti in `shared/protocol.py`;
questo consente di usare identico comportamento con il renderer PyGame o
Unity. Implementare gli adapter concreti per camera, ASR, dialogo, NFC,
stampante e ESP32 dietro interfacce esplicite, con timeout e retry.
