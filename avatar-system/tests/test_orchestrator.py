import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orchestrator import AvatarOrchestrator, DemoTts
from shared.protocol import AvatarState, Emotion


class OrchestratorTests(unittest.TestCase):
    def test_say_emits_lifecycle_and_visemes(self):
        events = []
        avatar = AvatarOrchestrator(events.append)

        asyncio.run(avatar.say("ciao", DemoTts(), Emotion.HAPPY))

        self.assertEqual(events[0].kind, "state")
        self.assertEqual(
            events[0].payload,
            {"state": AvatarState.SPEAKING.value, "emotion": Emotion.HAPPY.value},
        )
        self.assertTrue(any(event.kind == "viseme" for event in events))
        self.assertEqual(events[-1].payload, {"state": AvatarState.IDLE.value})
