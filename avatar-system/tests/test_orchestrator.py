import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator import AvatarOrchestrator, DemoTts
from shared.protocol import AvatarState, Emotion


def test_say_emits_lifecycle_and_visemes():
    events = []
    avatar = AvatarOrchestrator(events.append)

    asyncio.run(avatar.say("ciao", DemoTts(), Emotion.HAPPY))

    assert events[0].kind == "state"
    assert events[0].payload == {"state": AvatarState.SPEAKING.value, "emotion": Emotion.HAPPY.value}
    assert any(event.kind == "viseme" for event in events)
    assert events[-1].payload == {"state": AvatarState.IDLE.value}
