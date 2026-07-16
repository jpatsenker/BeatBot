# BeatBot WaveNet Synth

A VST3/AU synthesizer-sampler for macOS that **trains a stack of nested
WaveNet autoencoders on your own samples, inside the plugin**, then lets you
play and morph sounds by moving through the learned latent space.

- Load a sample or a whole folder of samples.
- Configure the autoencoder stack (nesting levels, window size, latent
  dims, channels, blocks, epochs, learning rate) and hit **Train**. Stage 0
  learns to compress raw audio windows; each further stage compresses
  sequences of the previous stage's embeddings, so the innermost latent
  covers seconds of audio.
- Shape sound with one knob per latent dimension (default position: 0), or
  load a longer audio file and **drag the context window** across its
  waveform — the plugin encodes that region and snaps the knobs to it.
- Play it from MIDI: a mappable trigger key (default middle C) with
  **Trigger / Gate / Loop** modes, Ableton-sampler style.
- Tame harsh output with the built-in **LP/HP/BP filter and compressor**.
- **Export/Import** the whole state — including trained weights — as a
  `.bbsynth` file.

Training runs **batch-parallel on the GPU via Metal** on macOS (the **M**
toggle next to Train, on by default). Untick it to force the
single-threaded CPU reference path for debugging — the Metal backend
self-tests against that CPU path at startup and falls back to it
automatically if anything is off.

See [`docs/DESIGN.md`](docs/DESIGN.md) for the architecture. The neural core
is dependency-free C++17 (hand-written backprop + Adam, verified by
gradient checks in `tests/`), so there is nothing to install besides a
compiler and CMake.

## Building on macOS

Requires Xcode command-line tools and CMake ≥ 3.22. JUCE is fetched
automatically.

```sh
cd wavenet-synth
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

The VST3 and AU are copied into `~/Library/Audio/Plug-Ins/` automatically
(`COPY_PLUGIN_AFTER_BUILD`), and a Standalone app lands in
`build/BeatBotWaveNet_artefacts/Release/Standalone/`. Rescan plugins in your
DAW and insert **BeatBot WaveNet Synth** on a MIDI track.

## Quick start

1. **Load Sample(s)…** or **Load Folder…** — anything WAV/AIFF/FLAC/MP3/OGG.
2. Pick an architecture (the defaults — 3 levels, 1024-frame windows, 8
   embeddings per level, 8 latent dims — are a good start) and press
   **Train**. Watch the per-stage loss converge; press again to cancel.
3. Play middle C (or click **Play (hold)**). Turn the latent knobs.
4. Optionally **Load Nav File…** and drag the highlighted window through the
   waveform to jump to real moments of the audio in latent space.
5. Filter/compress to taste, then **Export State…** to save the patch.

## Running the ML core tests (any OS)

```sh
cd wavenet-synth
cmake -B build-tests -DBBWN_BUILD_PLUGIN=OFF -DBBWN_BUILD_TESTS=ON
cmake --build build-tests && ctest --test-dir build-tests --output-on-failure
```
