#include "PluginProcessor.h"
#include "PluginEditor.h"

#if BBWN_HAS_METAL
 #include "../ml/MetalBackend.h"
#endif

namespace bbwn
{

namespace ids
{
    static const juce::String latentPrefix = "latent";
    static const juce::String mode        = "playMode";
    static const juce::String triggerNote = "triggerNote";
    static const juce::String filterType  = "filterType";
    static const juce::String cutoff      = "filterCutoff";
    static const juce::String resonance   = "filterRes";
    static const juce::String compOn      = "compOn";
    static const juce::String compThresh  = "compThreshold";
    static const juce::String compRatio   = "compRatio";
    static const juce::String compAttack  = "compAttack";
    static const juce::String compRelease = "compRelease";
    static const juce::String outGain     = "outputGain";
}

juce::AudioProcessorValueTreeState::ParameterLayout WaveNetSynthProcessor::createLayout()
{
    using namespace juce;
    AudioProcessorValueTreeState::ParameterLayout layout;

    // Latent knobs. All kMaxLatentDims exist as parameters so DAW automation
    // stays valid whatever architecture is trained; the UI shows the active ones.
    for (int i = 0; i < kMaxLatentDims; ++i)
        layout.add (std::make_unique<AudioParameterFloat> (
            ParameterID { ids::latentPrefix + String (i), 1 },
            "Latent " + String (i + 1),
            NormalisableRange<float> (-1.0f, 1.0f, 0.0f), 0.0f));

    layout.add (std::make_unique<AudioParameterChoice> (
        ParameterID { ids::mode, 1 }, "Play Mode",
        StringArray { "Trigger", "Gate", "Loop" }, 0));

    layout.add (std::make_unique<AudioParameterInt> (
        ParameterID { ids::triggerNote, 1 }, "Trigger Note", 0, 127, 60));

    layout.add (std::make_unique<AudioParameterChoice> (
        ParameterID { ids::filterType, 1 }, "Filter Type",
        StringArray { "Off", "Low-pass", "High-pass", "Band-pass" }, 0));

    layout.add (std::make_unique<AudioParameterFloat> (
        ParameterID { ids::cutoff, 1 }, "Filter Cutoff",
        NormalisableRange<float> (20.0f, 20000.0f, 0.0f, 0.25f), 2000.0f));

    layout.add (std::make_unique<AudioParameterFloat> (
        ParameterID { ids::resonance, 1 }, "Filter Resonance",
        NormalisableRange<float> (0.2f, 8.0f, 0.0f, 0.5f), 0.707f));

    layout.add (std::make_unique<AudioParameterBool> (
        ParameterID { ids::compOn, 1 }, "Compressor On", false));
    layout.add (std::make_unique<AudioParameterFloat> (
        ParameterID { ids::compThresh, 1 }, "Comp Threshold",
        NormalisableRange<float> (-60.0f, 0.0f, 0.1f), -12.0f));
    layout.add (std::make_unique<AudioParameterFloat> (
        ParameterID { ids::compRatio, 1 }, "Comp Ratio",
        NormalisableRange<float> (1.0f, 20.0f, 0.1f, 0.5f), 4.0f));
    layout.add (std::make_unique<AudioParameterFloat> (
        ParameterID { ids::compAttack, 1 }, "Comp Attack",
        NormalisableRange<float> (0.1f, 200.0f, 0.0f, 0.4f), 10.0f));
    layout.add (std::make_unique<AudioParameterFloat> (
        ParameterID { ids::compRelease, 1 }, "Comp Release",
        NormalisableRange<float> (10.0f, 1000.0f, 0.0f, 0.4f), 120.0f));

    layout.add (std::make_unique<AudioParameterFloat> (
        ParameterID { ids::outGain, 1 }, "Output Gain",
        NormalisableRange<float> (-24.0f, 12.0f, 0.1f), 0.0f));

    return layout;
}

WaveNetSynthProcessor::WaveNetSynthProcessor()
    : AudioProcessor (BusesProperties().withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "PARAMS", createLayout())
{
    for (int i = 0; i < kMaxLatentDims; ++i)
    {
        const auto id = ids::latentPrefix + juce::String (i);
        pLatent[i] = apvts.getRawParameterValue (id);
        apvts.addParameterListener (id, this);
    }
    pMode        = apvts.getRawParameterValue (ids::mode);
    pTriggerNote = apvts.getRawParameterValue (ids::triggerNote);
    pFilterType  = apvts.getRawParameterValue (ids::filterType);
    pFilterCutoff= apvts.getRawParameterValue (ids::cutoff);
    pFilterRes   = apvts.getRawParameterValue (ids::resonance);
    pCompOn      = apvts.getRawParameterValue (ids::compOn);
    pCompThresh  = apvts.getRawParameterValue (ids::compThresh);
    pCompRatio   = apvts.getRawParameterValue (ids::compRatio);
    pCompAttack  = apvts.getRawParameterValue (ids::compAttack);
    pCompRelease = apvts.getRawParameterValue (ids::compRelease);
    pOutGain     = apvts.getRawParameterValue (ids::outGain);

    renderThread.startThread();

    logMsg ("BeatBot WaveNet Synth started ("
            + juce::SystemStats::getOperatingSystemName()
            + ", " + juce::SystemStats::getCpuModel() + ")");
}

// ---------------------------------------------------------------------------
void WaveNetSynthProcessor::logMsg (const juce::String& message)
{
    const auto line = juce::Time::getCurrentTime().formatted ("%Y-%m-%d %H:%M:%S")
                    + " | " + message;
    std::lock_guard<std::mutex> lk (logMutex);
    logLines.add (line);
    if (logLines.size() > 4000)             // keep the log bounded
        logLines.removeRange (0, 1000);
}

juce::String WaveNetSynthProcessor::getLogText() const
{
    std::lock_guard<std::mutex> lk (logMutex);
    return logLines.joinIntoString ("\n") + "\n";
}

WaveNetSynthProcessor::~WaveNetSynthProcessor()
{
    cancelTraining();
    trainerThread.stopThread (10000);
    renderThread.stopThread (5000);
}

// ---------------------------------------------------------------------------
void WaveNetSynthProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    if (sampleRate != currentSampleRate)
        logMsg ("sample rate: " + juce::String (sampleRate) + " Hz");
    currentSampleRate = sampleRate;

    juce::dsp::ProcessSpec spec { sampleRate, (juce::uint32) samplesPerBlock,
                                  (juce::uint32) juce::jmax (1, getTotalNumOutputChannels()) };
    filter.prepare (spec);
    filter.reset();
    compressor.prepare (spec);
    compressor.reset();
    outputGain.prepare (spec);
    outputGain.setRampDurationSeconds (0.02);
}

bool WaveNetSynthProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto& out = layouts.getMainOutputChannelSet();
    return out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo();
}

void WaveNetSynthProcessor::processBlock (juce::AudioBuffer<float>& buffer,
                                          juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    buffer.clear();

    // ---- MIDI: learn, then trigger --------------------------------------
    const int trigNote = (int) pTriggerNote->load();
    for (const auto meta : midi)
    {
        const auto msg = meta.getMessage();
        if (msg.isNoteOn())
        {
            if (midiLearnArmed.exchange (false))
            {
                if (auto* p = apvts.getParameter (ids::triggerNote))
                    p->setValueNotifyingHost (p->convertTo0to1 ((float) msg.getNoteNumber()));
                continue;   // the learning key press doesn't also trigger
            }
            if (msg.getNoteNumber() == trigNote)
                startVoice();
        }
        else if (msg.isNoteOff() && msg.getNoteNumber() == trigNote)
            releaseVoice();
        else if (msg.isAllNotesOff() || msg.isAllSoundOff())
        {
            voice.held = false;
            voice.envTarget = 0.0f;
        }
    }
    midi.clear();

    // UI audition button behaves exactly like the trigger key.
    if (noteOnRequest.exchange (false))  startVoice();
    if (noteOffRequest.exchange (false)) releaseVoice();

    // ---- pull the latest rendered wavetable (lock-free on contention) ----
    {
        juce::SpinLock::ScopedTryLockType tl (playbackLock);
        if (tl.isLocked())
            voiceBuffer = playbackAudio;
    }

    // ---- voice ------------------------------------------------------------
    const int mode = (int) pMode->load();            // 0 Trigger, 1 Gate, 2 Loop
    const int numSamples = buffer.getNumSamples();
    float* out0 = buffer.getWritePointer (0);

    if (voice.active && voiceBuffer != nullptr && ! voiceBuffer->empty())
    {
        const auto& wav = *voiceBuffer;
        const int len = (int) wav.size();
        if (voice.pos >= len)
            voice.pos = 0;   // buffer was re-rendered shorter mid-play

        const float envStep = 1.0f / juce::jmax (1.0f, (float) (0.005 * currentSampleRate));

        for (int i = 0; i < numSamples; ++i)
        {
            out0[i] = wav[(size_t) voice.pos] * voice.env;

            voice.env += (voice.envTarget > voice.env ? envStep : -envStep);
            voice.env = juce::jlimit (0.0f, 1.0f, voice.env);
            if (voice.envTarget <= 0.0f && voice.env <= 0.0f)
            {
                voice.active = false;
                break;
            }

            if (++voice.pos >= len)
            {
                if (mode == 2 && voice.held)
                    voice.pos = 0;                    // loop while held
                else
                {
                    voice.pos = len - 1;              // hold last sample, fade out
                    voice.envTarget = 0.0f;
                }
            }
        }
    }
    else
        voice.active = voice.active && voiceBuffer != nullptr;

    for (int c = 1; c < buffer.getNumChannels(); ++c)
        buffer.copyFrom (c, 0, buffer, 0, 0, numSamples);

    // ---- post FX: filter -> compressor -> gain -----------------------------
    juce::dsp::AudioBlock<float> block (buffer);
    juce::dsp::ProcessContextReplacing<float> ctx (block);

    const int ft = (int) pFilterType->load();
    if (ft > 0)
    {
        filter.setType (ft == 1 ? juce::dsp::StateVariableTPTFilterType::lowpass
                      : ft == 2 ? juce::dsp::StateVariableTPTFilterType::highpass
                                : juce::dsp::StateVariableTPTFilterType::bandpass);
        filter.setCutoffFrequency (juce::jlimit (20.0f, (float) currentSampleRate * 0.45f,
                                                 pFilterCutoff->load()));
        filter.setResonance (pFilterRes->load());
        filter.process (ctx);
    }

    if (pCompOn->load() > 0.5f)
    {
        compressor.setThreshold (pCompThresh->load());
        compressor.setRatio (pCompRatio->load());
        compressor.setAttack (pCompAttack->load());
        compressor.setRelease (pCompRelease->load());
        compressor.process (ctx);
    }

    outputGain.setGainDecibels (pOutGain->load());
    outputGain.process (ctx);
}

void WaveNetSynthProcessor::startVoice()
{
    voice.active = true;
    voice.held = true;
    voice.pos = 0;
    voice.envTarget = 1.0f;    // env ramps from wherever it is: click-free retrigger
}

void WaveNetSynthProcessor::releaseVoice()
{
    voice.held = false;
    const int mode = (int) pMode->load();
    if (mode == 1 || mode == 2)     // Gate and Loop release on note-off
        voice.envTarget = 0.0f;     // Trigger ignores note-off
}

void WaveNetSynthProcessor::audition (bool on)
{
    (on ? noteOnRequest : noteOffRequest).store (true);
}

// ---------------------------------------------------------------------------
// sample library
bool WaveNetSynthProcessor::loadSampleFile (const juce::File& f)
{
    const bool ok = library.addFile (f, currentSampleRate);
    logMsg ((ok ? "loaded sample: " : "FAILED to load sample: ") + f.getFullPathName());
    return ok;
}

int WaveNetSynthProcessor::loadSampleDirectory (const juce::File& dir)
{
    const int n = library.addDirectory (dir, currentSampleRate);
    logMsg ("loaded " + juce::String (n) + " sample(s) from " + dir.getFullPathName());
    return n;
}

void WaveNetSynthProcessor::clearSamples()
{
    library.clear();
    logMsg ("sample library cleared");
}

juce::String WaveNetSynthProcessor::sampleSummary() const
{
    if (library.size() == 0)
        return "no samples loaded";
    size_t total = 0;
    for (int i = 0; i < library.size(); ++i)
        total += library[i].audio.size();
    return juce::String (library.size()) + " sample(s), "
         + juce::String ((double) total / currentSampleRate, 1) + " s of audio";
}

// ---------------------------------------------------------------------------
// training
void WaveNetSynthProcessor::startTraining()
{
    if (trainingActive.load())
        return;
    if (library.size() == 0)
    {
        logMsg ("train requested but no samples are loaded");
        return;
    }
    logMsg ("training started: levels=" + juce::String (pendingCfg.levels)
            + " window=" + juce::String (pendingCfg.windowSize)
            + " seqLen=" + juce::String (pendingCfg.seqLen)
            + " latentDim=" + juce::String (pendingCfg.latentDim)
            + " channels=" + juce::String (pendingCfg.channels)
            + " blocks=" + juce::String (pendingCfg.blocks)
            + " batch=" + juce::String (pendingCfg.batchSize)
            + " lr=" + juce::String (pendingCfg.learningRate, 6)
            + " targetLoss=" + juce::String (pendingCfg.targetLoss, 8)
            + " on " + sampleSummary());

    trainerThread.stopThread (2000);
    trainCancelFlag.store (false);
    trainingSnapshot = library.audioOnly();
    pendingCfg.sampleRate = currentSampleRate;

    {
        std::lock_guard<std::mutex> lk (statusMutex);
        trainStatus = {};
        trainStatus.active = true;
        trainStatus.numLevels = pendingCfg.levels;
        trainStatus.maxEpochs = pendingCfg.maxEpochs;
    }
    trainingActive.store (true);
    trainerThread.startThread();
}

void WaveNetSynthProcessor::cancelTraining()
{
    if (trainingActive.load())
        logMsg ("training cancel requested");
    trainCancelFlag.store (true);
}

void WaveNetSynthProcessor::TrainerThread::run()
{
    auto& p = proc;

    // Pick the compute backend. The M toggle requests Metal; anything that
    // stops Metal from working (non-Apple build, no device, kernel compile
    // failure, CPU-vs-GPU self-test mismatch) falls back to the CPU
    // reference backend and reports why.
    std::unique_ptr<TrainBackend> backend;
    juce::String backendLabel;
    if (p.useMetal.load())
    {
#if BBWN_HAS_METAL
        std::string err;
        backend = createMetalBackend (err);
        if (backend == nullptr)
        {
            backendLabel = "CPU (Metal failed: " + juce::String (err) + ")";
            p.logMsg ("Metal backend unavailable, falling back to CPU: " + juce::String (err));
        }
#else
        backendLabel = "CPU (Metal not available on this platform)";
        p.logMsg ("Metal requested but this build has no Metal support; using CPU");
#endif
    }
    else
        p.logMsg ("CPU debug mode selected (M toggle off)");

    if (backend == nullptr)
        backend = std::make_unique<CpuBackend>();
    if (backendLabel.isEmpty())
        backendLabel = backend->name();
    backend->setLogger ([&p] (const std::string& s) { p.logMsg (juce::String (s)); });
    p.logMsg ("training backend: " + backendLabel);

    {
        std::lock_guard<std::mutex> lk (p.statusMutex);
        p.trainStatus.backend = backendLabel;
    }

    bool ok = false;
    {
        std::lock_guard<std::mutex> modelLock (p.modelMutex);
        p.model.init (p.pendingCfg);
        int lastLevel = -1;
        float lastLoss = 0.0f;
        ok = Trainer::train (p.model, p.trainingSnapshot, p.trainCancelFlag,
            [&p, &lastLevel, &lastLoss] (const TrainProgress& tp)
            {
                if (! tp.finished && ! tp.cancelled)
                {
                    if (tp.level != lastLevel)
                    {
                        if (lastLevel >= 0)
                            p.logMsg ("stage " + juce::String (lastLevel + 1)
                                      + " converged, loss " + juce::String (lastLoss, 6));
                        p.logMsg ("stage " + juce::String (tp.level + 1) + "/"
                                  + juce::String (tp.numLevels) + " training...");
                        lastLevel = tp.level;
                    }
                    lastLoss = tp.loss;
                    if (tp.epoch % 50 == 0)
                        p.logMsg ("stage " + juce::String (tp.level + 1)
                                  + " epoch " + juce::String (tp.epoch)
                                  + " loss " + juce::String (tp.loss, 6));
                }
                std::lock_guard<std::mutex> lk (p.statusMutex);
                p.trainStatus.active    = ! (tp.finished || tp.cancelled);
                p.trainStatus.finished  = tp.finished;
                p.trainStatus.cancelled = tp.cancelled;
                p.trainStatus.level     = tp.level;
                p.trainStatus.numLevels = tp.numLevels;
                p.trainStatus.epoch     = tp.epoch;
                p.trainStatus.maxEpochs = tp.maxEpochs;
                p.trainStatus.loss      = tp.loss;
            },
            backend.get());
        if (ok)
            p.logMsg ("stage " + juce::String (lastLevel + 1) + " converged, loss "
                      + juce::String (lastLoss, 6));
        if (ok)
        {
            p.modelTrainedFlag.store (true);
            p.modelLatentDims.store (p.model.config().latentDim);
            p.modelContext.store (p.model.contextSamples());
        }
    }
    p.trainingActive.store (false);
    {
        std::lock_guard<std::mutex> lk (p.statusMutex);
        p.trainStatus.active = false;
        p.trainStatus.finished = ok;
        p.trainStatus.cancelled = ! ok;
    }
    p.logMsg (ok ? "training complete - context "
                     + juce::String (p.modelContext.load()) + " frames, "
                     + juce::String (p.modelLatentDims.load()) + " latent dims"
                 : "training did not complete (cancelled or no usable data)");
    if (ok)
        p.requestRender();
}

TrainStatus WaveNetSynthProcessor::getTrainStatus() const
{
    std::lock_guard<std::mutex> lk (statusMutex);
    return trainStatus;
}

bool WaveNetSynthProcessor::isModelTrained() const  { return modelTrainedFlag.load(); }
int WaveNetSynthProcessor::activeLatentDims() const { return modelLatentDims.load(); }
int WaveNetSynthProcessor::modelContextSamples() const { return modelContext.load(); }

// ---------------------------------------------------------------------------
// render thread
void WaveNetSynthProcessor::RenderThread::run()
{
    while (! threadShouldExit())
    {
        wait (100);
        if (threadShouldExit())
            return;
        proc.serviceNavEncode();
        if (proc.renderDirty.exchange (false))
            proc.renderLatentToBuffer();
    }
}

std::vector<float> WaveNetSynthProcessor::currentLatentVector() const
{
    const int dims = juce::jlimit (1, kMaxLatentDims, modelLatentDims.load());
    std::vector<float> z ((size_t) dims, 0.0f);
    for (int i = 0; i < dims; ++i)
        z[(size_t) i] = pLatent[i]->load();
    return z;
}

void WaveNetSynthProcessor::setLatentParams (const std::vector<float>& z)
{
    for (int i = 0; i < (int) z.size() && i < kMaxLatentDims; ++i)
    {
        if (auto* p = apvts.getParameter (ids::latentPrefix + juce::String (i)))
            p->setValueNotifyingHost (p->convertTo0to1 (juce::jlimit (-1.0f, 1.0f, z[(size_t) i])));
    }
}

void WaveNetSynthProcessor::renderLatentToBuffer()
{
    if (! modelTrainedFlag.load())
        return;

    std::unique_lock<std::mutex> lk (modelMutex, std::try_to_lock);
    if (! lk.owns_lock())
    {
        renderDirty.store (true);   // training holds the model; retry shortly
        return;
    }

    auto audio = model.decodeToAudio (currentLatentVector());

    // clamp and apply short edge fades so one-shot playback is click-free
    const int fade = juce::jmin ((int) audio.size() / 4, (int) (0.005 * currentSampleRate));
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = juce::jlimit (-1.0f, 1.0f, audio[i]);
    for (int i = 0; i < fade; ++i)
    {
        const float g = (float) i / (float) fade;
        audio[(size_t) i] *= g;
        audio[audio.size() - 1 - (size_t) i] *= g;
    }

    auto shared = std::make_shared<const std::vector<float>> (std::move (audio));
    {
        juce::SpinLock::ScopedLockType sl (playbackLock);
        playbackAudio = std::move (shared);
    }
}

void WaveNetSynthProcessor::serviceNavEncode()
{
    if (! navEncodePending.exchange (false))
        return;
    if (! modelTrainedFlag.load() || navClip.empty())
        return;

    std::unique_lock<std::mutex> lk (modelMutex, std::try_to_lock);
    if (! lk.owns_lock())
        return;

    const int context = model.contextSamples();
    const auto pos = navPosition.load();
    const int maxStart = juce::jmax (0, (int) navClip.size() - context);
    const int start = (int) std::round (pos * (double) maxStart);

    std::vector<float> region ((size_t) context, 0.0f);
    const int avail = juce::jmin (context, (int) navClip.size() - start);
    if (avail > 0)
        std::copy (navClip.begin() + start, navClip.begin() + start + avail, region.begin());

    const auto z = model.encodeAudio (region.data(), context);
    lk.unlock();

    setLatentParams (z);   // parameterChanged marks the render dirty
}

void WaveNetSynthProcessor::parameterChanged (const juce::String& id, float)
{
    if (id.startsWith (ids::latentPrefix))
        requestRender();
}

// ---------------------------------------------------------------------------
// navigation clip
bool WaveNetSynthProcessor::loadNavFile (const juce::File& f)
{
    SampleLibrary tmp;
    if (! tmp.addFile (f, currentSampleRate))
    {
        logMsg ("FAILED to load nav file: " + f.getFullPathName());
        return false;
    }
    logMsg ("loaded nav file: " + f.getFullPathName());
    navClip = tmp[0].audio;
    navPath = f.getFullPathName();
    navPosition.store (0.0);
    return true;
}

void WaveNetSynthProcessor::setNavPosition (double pos01)
{
    navPosition.store (juce::jlimit (0.0, 1.0, pos01));
    navEncodePending.store (true);
    renderThread.notify();
}

// ---------------------------------------------------------------------------
// state
void WaveNetSynthProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    juce::ValueTree root ("BBWNSynth");
    root.setProperty ("version", 1, nullptr);
    root.appendChild (apvts.copyState(), nullptr);

    juce::ValueTree cfg ("Config");
    cfg.setProperty ("windowSize", pendingCfg.windowSize, nullptr);
    cfg.setProperty ("seqLen",     pendingCfg.seqLen, nullptr);
    cfg.setProperty ("levels",     pendingCfg.levels, nullptr);
    cfg.setProperty ("channels",   pendingCfg.channels, nullptr);
    cfg.setProperty ("blocks",     pendingCfg.blocks, nullptr);
    cfg.setProperty ("latentDim",  pendingCfg.latentDim, nullptr);
    cfg.setProperty ("learningRate", pendingCfg.learningRate, nullptr);
    cfg.setProperty ("targetLoss", pendingCfg.targetLoss, nullptr);
    cfg.setProperty ("maxEpochs",  pendingCfg.maxEpochs, nullptr);
    cfg.setProperty ("batchSize",  pendingCfg.batchSize, nullptr);
    root.appendChild (cfg, nullptr);

    root.setProperty ("useMetal", useMetal.load(), nullptr);
    root.setProperty ("navPath", navPath, nullptr);
    root.setProperty ("navPosition", navPosition.load(), nullptr);
    root.setProperty ("samplePaths", library.paths().joinIntoString ("\n"), nullptr);

    // Model weights: skipped only if the trainer currently owns the model.
    {
        std::unique_lock<std::mutex> lk (modelMutex, std::try_to_lock);
        if (lk.owns_lock() && modelTrainedFlag.load())
        {
            std::vector<uint8_t> blob;
            model.save (blob);
            root.setProperty ("modelBlob",
                              juce::var (juce::MemoryBlock (blob.data(), blob.size())),
                              nullptr);
        }
    }

    juce::MemoryOutputStream mos (destData, false);
    root.writeToStream (mos);
}

void WaveNetSynthProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    auto root = juce::ValueTree::readFromData (data, (size_t) sizeInBytes);
    if (! root.isValid() || ! root.hasType ("BBWNSynth"))
        return;

    if (auto params = root.getChildWithName (apvts.state.getType()); params.isValid())
        apvts.replaceState (params);

    if (auto cfg = root.getChildWithName ("Config"); cfg.isValid())
    {
        pendingCfg.windowSize   = (int) cfg.getProperty ("windowSize", pendingCfg.windowSize);
        pendingCfg.seqLen       = (int) cfg.getProperty ("seqLen", pendingCfg.seqLen);
        pendingCfg.levels       = (int) cfg.getProperty ("levels", pendingCfg.levels);
        pendingCfg.channels     = (int) cfg.getProperty ("channels", pendingCfg.channels);
        pendingCfg.blocks       = (int) cfg.getProperty ("blocks", pendingCfg.blocks);
        pendingCfg.latentDim    = (int) cfg.getProperty ("latentDim", pendingCfg.latentDim);
        pendingCfg.learningRate = (float) (double) cfg.getProperty ("learningRate", pendingCfg.learningRate);
        pendingCfg.targetLoss   = (float) (double) cfg.getProperty ("targetLoss", pendingCfg.targetLoss);
        pendingCfg.maxEpochs    = (int) cfg.getProperty ("maxEpochs", pendingCfg.maxEpochs);
        pendingCfg.batchSize    = (int) cfg.getProperty ("batchSize", pendingCfg.batchSize);
    }

    if (auto* mb = root.getProperty ("modelBlob").getBinaryData())
    {
        std::unique_lock<std::mutex> lk (modelMutex, std::try_to_lock);
        if (lk.owns_lock() && model.load ((const uint8_t*) mb->getData(), mb->getSize()))
        {
            modelTrainedFlag.store (model.isTrained());
            modelLatentDims.store (model.config().latentDim);
            modelContext.store (model.contextSamples());
            logMsg ("state restored: trained model, "
                    + juce::String (modelLatentDims.load()) + " latent dims, context "
                    + juce::String (modelContext.load()) + " frames");
        }
        else
            logMsg ("state restore: FAILED to load model weights blob ("
                    + juce::String ((juce::int64) mb->getSize()) + " bytes)");
    }
    else
        logMsg ("state restored (no trained model in state)");

    useMetal.store ((bool) root.getProperty ("useMetal", true));

    // Best-effort reload of referenced audio (paths may no longer exist; the
    // model weights above already carry the sound).
    if (auto nav = root.getProperty ("navPath").toString(); nav.isNotEmpty())
        loadNavFile (juce::File (nav));
    navPosition.store ((double) root.getProperty ("navPosition", 0.0));

    library.clear();
    juce::StringArray paths;
    paths.addLines (root.getProperty ("samplePaths").toString());
    for (const auto& path : paths)
        if (path.isNotEmpty())
            library.addFile (juce::File (path), currentSampleRate);

    requestRender();
}

bool WaveNetSynthProcessor::exportStateFile (const juce::File& f)
{
    juce::MemoryBlock mb;
    getStateInformation (mb);
    const bool ok = f.replaceWithData (mb.getData(), mb.getSize());
    logMsg ((ok ? "exported state to " : "FAILED to export state to ")
            + f.getFullPathName()
            + " (" + juce::String ((juce::int64) mb.getSize()) + " bytes)");
    return ok;
}

bool WaveNetSynthProcessor::importStateFile (const juce::File& f)
{
    juce::MemoryBlock mb;
    if (! f.loadFileAsData (mb))
    {
        logMsg ("FAILED to read state file: " + f.getFullPathName());
        return false;
    }
    logMsg ("importing state from " + f.getFullPathName());
    setStateInformation (mb.getData(), (int) mb.getSize());
    return true;
}

// ---------------------------------------------------------------------------
juce::AudioProcessorEditor* WaveNetSynthProcessor::createEditor()
{
    return new WaveNetSynthEditor (*this);
}

} // namespace bbwn

// JUCE plugin entry point
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new bbwn::WaveNetSynthProcessor();
}
