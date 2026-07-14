"""Bridge TCP JSON-lines per Unity. Non esporlo su rete non fidata senza TLS/auth."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from orchestrator import AvatarOrchestrator, DemoTts
from shared.protocol import AvatarCommand, Emotion


clients: set[asyncio.StreamWriter] = set()


def publish(command: AvatarCommand) -> None:
    line = (command.to_json() + "\n").encode()
    for client in list(clients):
        client.write(line)


async def connected(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    clients.add(writer)
    try:
        while await reader.readline():
            pass  # Riservato a eventi touch/telemetria con schema validato.
    finally:
        clients.discard(writer)
        writer.close()
        await writer.wait_closed()


async def main() -> None:
    server = await asyncio.start_server(connected, "127.0.0.1", 8765)
    orchestrator = AvatarOrchestrator(publish)
    async with server:
        await asyncio.gather(server.serve_forever(), orchestrator.say(
            "Benvenuto. Tocca lo schermo per iniziare.", DemoTts(), Emotion.HAPPY
        ))


if __name__ == "__main__":
    asyncio.run(main())
