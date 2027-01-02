# Adaptive-Bitrate Video Player

An adaptive-bitrate video player that drops its target bitrate through a guarded branch when the playback buffer would run out within a stall horizon.

Run from the repository root:

```bash
uv run python -m examples.video_player.video_player
```

The default run prints the 30-tick table and regenerates the result figure, the structure graph and the animation under `docs/assets/examples/video_player/`. See [the documentation page](../../docs/examples/video_player.md).
