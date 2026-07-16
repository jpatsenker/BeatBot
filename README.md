# BeatBot WaveNet Synth

A VST3/AU synthesizer-sampler for macOS that trains a stack of nested
WaveNet autoencoders on your own samples — inside the plugin — and lets you
play and morph sounds by moving through the learned latent space.

All plugin code lives in [`wavenet-synth/`](wavenet-synth/). Architecture
details are in [`wavenet-synth/docs/DESIGN.md`](wavenet-synth/docs/DESIGN.md).

## Requirements

- macOS (Apple silicon or Intel). Training uses the GPU via Metal, with a
  single-threaded CPU fallback for debugging.
- Xcode command-line tools: `xcode-select --install`
- CMake ≥ 3.22: `brew install cmake`

Nothing else — JUCE is downloaded automatically by the build, and the
neural network core is dependency-free C++ (no Python, no libtorch).

## Build & install

```sh
git clone https://github.com/jpatsenker/BeatBot.git
cd BeatBot/wavenet-synth
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

The build produces and auto-installs:

| Artifact | Location |
|----------|----------|
| VST3 | `~/Library/Audio/Plug-Ins/VST3/BeatBot WaveNet Synth.vst3` |
| AU | `~/Library/Audio/Plug-Ins/Components/BeatBot WaveNet Synth.component` |
| Standalone app | `wavenet-synth/build/BeatBotWaveNet_artefacts/Release/Standalone/` |

## Run

**Standalone (quickest way to try it):** open the Standalone app, pick an
audio output and MIDI input under Options → Audio/MIDI Settings.

**In a DAW (Ableton, Logic, Reaper, …):** rescan plugins, then insert
**BeatBot WaveNet Synth** as an instrument on a MIDI track. In Ableton:
Preferences → Plug-Ins → make sure VST3 is enabled, then find it under
Plug-Ins in the browser.

## Using the synth

1. **Load samples** — *Load Sample(s)…* for individual files or *Load
   Folder…* for a whole directory (WAV/AIFF/FLAC/MP3/OGG, scanned
   recursively).
2. **Train** — pick an architecture in *Architecture / Train* (the defaults
   are a good start: 3 nested levels, 1024-frame windows, 8 latent dims)
   and press **Train**. The status line shows per-stage epoch and loss;
   training stops at the target loss or when it plateaus. Press again to
   cancel. The **M** toggle (on by default) trains on the GPU via Metal;
   untick it for the single-threaded CPU debug mode.
3. **Play** — hit middle C on your MIDI keyboard (or hold the *Play* button).
   Change the trigger key with *MIDI Learn* or the note box, and pick a
   mode: **Trigger** (one-shot), **Gate** (while held), **Loop** (loops
   while held).
4. **Explore the latent space** — turn the latent knobs (they default to
   0), or *Load Nav File…* and drag the highlighted window across the
   waveform: the plugin encodes that region and snaps the knobs to it.
5. **Tame the output** — LP/HP/BP filter and compressor at the end of the
   chain, plus output gain.
6. **Save your patch** — *Export State…* writes a `.bbsynth` file including
   the trained weights; *Import State…* restores it anywhere, no source
   samples needed. DAW session save/restore captures the same state
   automatically.

## Tests (any OS, no JUCE needed)

```sh
cd wavenet-synth
cmake -B build-tests -DBBWN_BUILD_PLUGIN=OFF -DBBWN_BUILD_TESTS=ON
cmake --build build-tests && ctest --test-dir build-tests --output-on-failure
```

Runs gradient checks against finite differences, end-to-end training on
synthetic audio, and serialization round-trips.
