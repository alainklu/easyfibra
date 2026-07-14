import time

from avatar_engine.transport.protocol import (
    AvatarStateMessage,
    BiometricIdentityMessage,
    ControlCommand,
    EventMessage,
    TtsAudioChunkMessage,
)
from avatar_engine.transport.zmq_bus import (
    BiometricSubscriber,
    ControlPublisher,
    ControlSubscriber,
    EventsCollector,
    EventsPusher,
    StatePublisher,
    StateSubscriber,
    TtsAudioSubscriber,
)


def _wait_for(predicate, timeout_s: float = 3.0, interval_s: float = 0.02):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = predicate()
        if result is not None:
            return result
        time.sleep(interval_s)
    raise AssertionError("timeout in attesa del messaggio ZMQ")


def test_state_pub_sub_roundtrip():
    pub = StatePublisher("tcp://127.0.0.1:*")
    sub = StateSubscriber(pub.resolved_endpoint, topics=["avatar/state"])
    try:
        # PUB/SUB su TCP richiede un breve "slow joiner" delay prima che la
        # subscription sia effettiva lato publisher.
        time.sleep(0.2)
        msg = AvatarStateMessage(seq=42, timestamp=1.0, mouth_open=0.5)

        def _send_and_check():
            pub.send(msg, "avatar/state")
            return sub.recv()

        topic, received = _wait_for(_send_and_check)
        assert topic == "avatar/state"
        assert received.seq == 42
        assert received.mouth_open == 0.5
    finally:
        pub.close()
        sub.close()


def test_control_pub_sub_topic_filtering():
    pub = ControlPublisher("tcp://127.0.0.1:*")
    sub = ControlSubscriber(pub.resolved_endpoint, topics=["avatar/control"])
    try:
        time.sleep(0.2)
        cmd = ControlCommand(command="reset_pose")

        def _send_and_check():
            pub.send(cmd, "avatar/control")
            return sub.recv()

        topic, received = _wait_for(_send_and_check)
        assert topic == "avatar/control"
        assert received.command == "reset_pose"
    finally:
        pub.close()
        sub.close()


def test_events_push_pull_roundtrip():
    collector = EventsCollector("tcp://127.0.0.1:*")
    pusher = EventsPusher(collector.endpoint)
    try:
        time.sleep(0.1)
        evt = EventMessage(event="renderer_ready", data={"fps": 60})
        pusher.send(evt)
        received = _wait_for(collector.recv)
        assert received.event == "renderer_ready"
        assert received.data == {"fps": 60}
    finally:
        pusher.close()
        collector.close()


def test_tts_audio_subscriber_receives_chunk_messages():
    from avatar_engine.transport.zmq_bus import _Publisher

    raw_pub = _Publisher("tcp://127.0.0.1:*", TtsAudioChunkMessage)
    sub = TtsAudioSubscriber(raw_pub.resolved_endpoint, topics=["tts/audio"])
    try:
        time.sleep(0.2)
        msg = TtsAudioChunkMessage(seq=1, timestamp=1.0, sample_rate=16000, pcm_base64="AAAA")

        def _send_and_check():
            raw_pub.send(msg, "tts/audio")
            return sub.recv()

        topic, received = _wait_for(_send_and_check)
        assert topic == "tts/audio"
        assert received.sample_rate == 16000
    finally:
        raw_pub.close()
        sub.close()


def test_biometric_subscriber_receives_identity_messages():
    from avatar_engine.transport.zmq_bus import _Publisher

    raw_pub = _Publisher("tcp://127.0.0.1:*", BiometricIdentityMessage)
    sub = BiometricSubscriber(raw_pub.resolved_endpoint, topics=["biometric/identity"])
    try:
        time.sleep(0.2)
        msg = BiometricIdentityMessage(timestamp=1.0, person_id="p42", confidence=0.9, is_known=True)

        def _send_and_check():
            raw_pub.send(msg, "biometric/identity")
            return sub.recv()

        topic, received = _wait_for(_send_and_check)
        assert topic == "biometric/identity"
        assert received.person_id == "p42"
    finally:
        raw_pub.close()
        sub.close()
