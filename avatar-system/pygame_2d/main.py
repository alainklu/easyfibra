"""Renderer 2D PyGame: esegui da avatar-system con `python -m pygame_2d.main`."""
from __future__ import annotations

import math
import queue
import threading

import pygame

from orchestrator import AvatarOrchestrator, DemoTts
from shared.protocol import AvatarCommand, Emotion

WIDTH, HEIGHT = 1920, 1080


class Face:
    def __init__(self) -> None:
        self.gaze = (0.0, 0.0)
        self.emotion = Emotion.NEUTRAL
        self.mouth = 0.0
        self.state = "IDLE"

    def command(self, command: AvatarCommand) -> None:
        if command.kind == "gaze":
            self.gaze = (float(command.payload["x"]), float(command.payload["y"]))
        elif command.kind == "viseme":
            self.mouth = float(command.payload["openness"])
        elif command.kind == "state":
            self.state = command.payload["state"]
            if "emotion" in command.payload:
                self.emotion = Emotion(command.payload["emotion"])

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        screen.fill((13, 20, 40))
        center = (WIDTH // 2, HEIGHT // 2)
        pygame.draw.circle(screen, (236, 190, 150), center, 350)
        gx, gy = int(self.gaze[0] * 25), int(self.gaze[1] * 20)
        for ex in (-130, 130):
            pygame.draw.ellipse(screen, (250, 250, 250), (center[0] + ex - 75, center[1] - 90, 150, 90))
            pygame.draw.circle(screen, (20, 40, 80), (center[0] + ex + gx, center[1] - 45 + gy), 35)
        if self.emotion == Emotion.SURPRISED:
            mouth_rect = pygame.Rect(center[0] - 55, center[1] + 125, 110, 110)
        elif self.emotion == Emotion.SAD:
            mouth_rect = pygame.Rect(center[0] - 120, center[1] + 150, 240, 55)
            pygame.draw.arc(screen, (75, 30, 35), mouth_rect, math.pi, 2 * math.pi, 12)
            mouth_rect = None
        else:
            mouth_rect = pygame.Rect(center[0] - 120, center[1] + 130, 240, int(20 + 95 * self.mouth))
        if mouth_rect:
            pygame.draw.ellipse(screen, (75, 30, 35), mouth_rect)
        text = font.render(self.state, True, (175, 210, 255))
        screen.blit(text, (40, 40))


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.FULLSCREEN)
    pygame.display.set_caption("Avatar 2D")
    font = pygame.font.SysFont("sans", 42)
    commands: queue.Queue[AvatarCommand] = queue.Queue()
    face = Face()
    orchestrator = AvatarOrchestrator(commands.put)

    def speak() -> None:
        import asyncio
        asyncio.run(orchestrator.say("Ciao, come posso aiutarti?", DemoTts(), Emotion.HAPPY))

    running, clock = True, pygame.time.Clock()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                threading.Thread(target=speak, daemon=True).start()
            if event.type == pygame.MOUSEMOTION:
                x, y = event.pos
                commands.put(AvatarCommand.create("gaze", x=(x / WIDTH - .5) * 2, y=(y / HEIGHT - .5) * 2))
        while not commands.empty():
            face.command(commands.get_nowait())
        face.draw(screen, font)
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
