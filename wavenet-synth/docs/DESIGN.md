# BeatBot WaveNet Synth — Design

A VST3/AU synthesizer-sampler whose sound engine is a **stack of nested
WaveNet autoencoders trained inside the plugin** on a user-supplied sample
library. The user picks a point in the innermost latent space (with knobs or
by scrubbing a reference audio file) and the cascade of decoders turns that
point into audio.

## 1. Requirements → components

| # | Requirement | Component |
|---|-------------|-----------|
| 1 | Stream in a sample / sample library | `SampleLibrary` (JUCE `AudioFormatManager`, recursive directory scan, mono mixdown + resample) |
| 2 | Configurable WaveNet autoencoder stack + Train button | `ml/` core (`WaveNetAutoencoder`, `HierarchicalModel`, `Trainer`) + trainer thread |
| 3 | Latent knobs + sampler-style navigation of a file | `latent0..15` parameters, `SamplerView`, encoder-driven knob updates |
| 4 | Import/export state including weights | binary model blob inside plugin state + `.bbsynth` file I/O |
| 5 | Compressor + HP/LP/BP filter | `juce::dsp::StateVariableTPTFilter` + `juce::dsp::Compressor` post chain |
| 6 | MIDI-mappable key, loop/trigger/gate | `triggerNote` parameter (default 60 = middle C), MIDI-learn, 3 play modes |

## 2. The ML core (`src/ml/`, dependency-free C++17)

The core is header-only and has **zero dependencies** (no libtorch, no
Python), so the plugin trains anywhere it runs and the same headers compile
in a plain unit test (`tests/test_ml.cpp`). Everything is float32 CPU math
with hand-written backprop, verified against finite differences in the test.

### One stage: `WaveNetAutoencoder`

```
encoder:  x (inCh × W) ─ 1×1 conv ─▶ C×W ─ B × gated residual blocks ─▶ C×W
                                            (causal dilated convs, k=2,
                                             dilation 1,2,4,…; WaveNet's
                                             tanh ⊙ sigmoid gating)
          ─ flatten ─ Dense ─ tanh ─▶ z ∈ [-1,1]^D

decoder:  z ─ Dense ─▶ C×W ─ B × gated residual blocks ─ 1×1 conv ─▶ x̂ (inCh × W)
```

Loss is MSE(x̂, x); optimisation is Adam over minibatches. The latent is
tanh-bounded, which gives the knobs a fixed [-1, 1] range and makes stacking
well-defined (stage k+1's input is guaranteed to be in the same range).

### The nested stack: `HierarchicalModel`

- **Stage 0** autoencodes raw audio windows of `windowSize` frames → one
  D-dimensional embedding per window (requirement: "utilize the frames of
  the audio directly, for a short n-frame section").
- **Stage k ≥ 1** autoencodes sequences of `seqLen` *consecutive stage-(k-1)
  embeddings* (a D × seqLen tensor) → one D-dim embedding (requirement:
  "utilize the previous network's latent space embeddings … for a longer
  audio string of n embeddings").
- `levels` is the "number of nested layers" configuration.

The innermost latent therefore summarises
`windowSize × seqLen^(levels-1)` audio frames (defaults: 1024 × 8² ≈ 1.5 s
at 44.1 kHz). Decoding recursively expands: inner z → seqLen embeddings →
… → seqLen^(levels-1) audio windows, concatenated (with 5 ms edge fades at
playback time).

### Training curriculum (`Trainer`)

Stages train **sequentially to convergence**, exactly as the nesting
demands: stage 0 on audio windows (hop W/2 for data augmentation), then the
library is encoded through stage 0 at hop W and stage 1 trains on the
resulting embedding sequences, and so on outward. Per-stage stopping:
`loss < targetLoss`, or a 25-epoch plateau (< 0.1 % relative improvement),
or `maxEpochs`. Progress streams to the UI via callback; the run is
cancellable between windows.

## 3. Threading model

Four actors, no model math on the audio thread, no locks held by it that
anyone holds for long:

| Thread | Does | Sync |
|--------|------|------|
| Audio | plays the pre-rendered wavetable, envelope, post FX | `SpinLock` try-lock to swap in the latest render; atomics for params |
| Message (UI) | file loading, config edits, knob gestures | owns `SampleLibrary`, `pendingCfg` |
| Trainer (`juce::Thread`) | `Trainer::train` on a snapshot of the library | holds `modelMutex` for the whole run |
| Render (`juce::Thread`) | decodes latent → audio whenever knobs change; services sampler-view encode requests | `modelMutex` try-lock (skips while training), swaps buffer under `SpinLock` |

Latent knob changes mark a dirty flag; the render thread wakes, decodes the
full context (tens of ms of CPU), fades the edges, clamps, and swaps the
buffer in. Playback keeps running on the old buffer until the swap.

## 4. Latent control & sampler navigation

- 16 latent parameters always exist (`latent0..15`, default **0** as
  specified) so DAW automation/MIDI mapping stays valid across retrains;
  the UI enables the first `latentDim` of them. Knobs move the point
  directly in the inner latent space.
- A **navigation file** can be loaded into the `SamplerView`: it draws the
  waveform plus a highlight exactly `contextSamples()` wide — the region
  currently inside the inner WaveNet's context window. Dragging it runs the
  full **encoder** stack over that region on the render thread and writes
  the resulting z back into the latent parameters (so the knobs visibly move
  to the encoded point, and can be nudged from there).

## 5. State

`getStateInformation` serialises one `ValueTree`: all parameters, the
architecture config, sample/nav file paths, nav position, and the trained
weights as a binary blob (`HierarchicalModel::save`: magic `BBWN`, version,
config, every parameter tensor in deterministic order). The **Export/Import
State** buttons write/read the identical blob as a `.bbsynth` file, so a
patch (weights included — the sound needs no sample files to play) can be
moved between machines. Host session save/restore uses the same path.

## 6. Playback (requirement 6)

Monophonic, sampler-style. `triggerNote` (default middle C = 60) is a plugin
parameter, so hosts can map/automate it; the **MIDI Learn** button arms
capture of the next note-on. Modes, matching Ableton Simpler/Sampler
semantics:

- **Trigger** — note-on plays the decoded buffer to the end; note-off ignored.
- **Gate** — sounds only while held; note-off releases.
- **Loop** — loops the buffer while held; note-off releases.

A 5 ms linear envelope makes starts/stops/retriggers click-free; buffer edge
fades handle loop seams.

## 7. Post FX (requirement 5)

Fixed chain after the voice: **state-variable TPT filter** (Off/LP/HP/BP,
20 Hz–20 kHz, resonance) → **compressor** (threshold/ratio/attack/release,
bypassable) → output gain. All are ordinary parameters, so they're
automatable and MIDI-mappable in any host.

## 8. Known trade-offs

- Training is single-threaded CPU float math. Defaults (2048-window cap,
  24 channels, 4 blocks) train in minutes, not hours; heavier configs cost
  accordingly. An obvious future win is batch-parallel gradient
  accumulation across cores, or a Metal/Accelerate backend on macOS.
- Decoding stitches non-overlapping windows; edge fades mask seams but an
  overlap-add decoder would be smoother.
- The model blob layout is native-endian float32 — fine for the
  macOS/arm64+x86_64 targets this is built for.
- Playback is monophonic and unpitched by design (the trigger key fires the
  decode, like a sampler pad); repitching the decoded buffer across the
  keyboard would be a natural extension.
