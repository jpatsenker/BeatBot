#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

#include "../ml/Trainer.h"
#include "SampleLibrary.h"

namespace bbwn
{

constexpr int kMaxLatentDims = 16;

// Snapshot of training progress for the UI (polled from a Timer).
struct TrainStatus
{
    bool active = false;
    bool finished = false;
    bool cancelled = false;
    int level = 0, numLevels = 1;
    int epoch = 0, maxEpochs = 1;
    float loss = 0.0f;
    juce::String backend;   // which compute backend the current/last run used
};

class WaveNetSynthProcessor : public juce::AudioProcessor,
                              private juce::AudioProcessorValueTreeState::Listener
{
public:
    WaveNetSynthProcessor();
    ~WaveNetSynthProcessor() override;

    // ---- AudioProcessor --------------------------------------------------
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override                        { return true; }
    const juce::String getName() const override            { return "BeatBot WaveNet Synth"; }
    bool acceptsMidi() const override                      { return true; }
    bool producesMidi() const override                     { return false; }
    double getTailLengthSeconds() const override           { return 0.0; }
    int getNumPrograms() override                          { return 1; }
    int getCurrentProgram() override                       { return 0; }
    void setCurrentProgram (int) override                  {}
    const juce::String getProgramName (int) override       { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    // ---- sample library (message thread) ----------------------------------
    bool loadSampleFile (const juce::File& f);
    int loadSampleDirectory (const juce::File& dir);
    void clearSamples();
    int numSamples() const                                 { return library.size(); }
    juce::String sampleSummary() const;

    // ---- architecture / training ------------------------------------------
    HierConfig& pendingConfig()                            { return pendingCfg; }
    void startTraining();
    void cancelTraining();
    TrainStatus getTrainStatus() const;
    bool isModelTrained() const;
    int activeLatentDims() const;
    int modelContextSamples() const;

    // Metal batch-parallel training vs single-threaded CPU debug mode.
    // The flag is a request: if Metal is unavailable (non-Apple build, no
    // device, failed self-test) training falls back to CPU and says so.
    void setUseMetal (bool shouldUse)      { useMetal.store (shouldUse); }
    bool getUseMetal() const               { return useMetal.load(); }

    // ---- diagnostic log ----------------------------------------------------
    // Timestamped in-memory log of everything diagnosable (backend selection,
    // Metal errors, training lifecycle, file I/O). The editor's "Save Log"
    // button writes it to a text file. Thread-safe via mutex — callable from
    // any thread EXCEPT the audio thread (processBlock must never log).
    void logMsg (const juce::String& message);
    juce::String getLogText() const;

    // ---- navigation clip / sampler view ------------------------------------
    bool loadNavFile (const juce::File& f);
    const std::vector<float>& getNavClip() const           { return navClip; }
    juce::String getNavPath() const                        { return navPath; }
    double getNavPosition() const                          { return navPosition.load(); }
    void setNavPosition (double pos01);   // triggers async encode -> knob update

    // ---- state file import/export -------------------------------------------
    bool exportStateFile (const juce::File& f);
    bool importStateFile (const juce::File& f);
    static constexpr const char* stateFileExtension = ".bbsynth";

    // ---- playback / MIDI ------------------------------------------------------
    void audition (bool on);              // UI play button, behaves like the key
    void armMidiLearn()                    { midiLearnArmed.store (true); }
    bool isMidiLearnArmed() const          { return midiLearnArmed.load(); }

    juce::AudioProcessorValueTreeState apvts;

private:
    // ---- parameter plumbing ----------------------------------------------
    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    void parameterChanged (const juce::String& parameterID, float newValue) override;
    std::vector<float> currentLatentVector() const;
    void setLatentParams (const std::vector<float>& z);

    // ---- background render thread ------------------------------------------
    // Decodes the current latent point into an audio buffer whenever the
    // latents change, and services sampler-view encode requests. Keeps all
    // model math off both the audio and message threads.
    class RenderThread : public juce::Thread
    {
    public:
        explicit RenderThread (WaveNetSynthProcessor& p)
            : juce::Thread ("BBWN Render"), proc (p) {}
        void run() override;
        WaveNetSynthProcessor& proc;
    };

    class TrainerThread : public juce::Thread
    {
    public:
        explicit TrainerThread (WaveNetSynthProcessor& p)
            : juce::Thread ("BBWN Trainer"), proc (p) {}
        void run() override;
        WaveNetSynthProcessor& proc;
    };

    void renderLatentToBuffer();          // called on render thread
    void serviceNavEncode();              // called on render thread
    void requestRender()                  { renderDirty.store (true); renderThread.notify(); }

    void startVoice();
    void releaseVoice();

    // ---- model + threads ----------------------------------------------------
    HierarchicalModel model;
    mutable std::mutex modelMutex;        // held by trainer for the whole run
    HierConfig pendingCfg;                // UI-edited architecture (message thread)

    TrainerThread trainerThread { *this };
    RenderThread renderThread { *this };
    std::atomic<bool> trainingActive { false };
    std::atomic<bool> trainCancelFlag { false };
    std::atomic<bool> useMetal { true };
    std::atomic<bool> modelTrainedFlag { false };
    std::atomic<int> modelLatentDims { 8 };
    std::atomic<int> modelContext { 0 };

    mutable std::mutex statusMutex;
    TrainStatus trainStatus;

    mutable std::mutex logMutex;
    juce::StringArray logLines;

    // ---- sample data ----------------------------------------------------------
    SampleLibrary library;
    std::vector<std::vector<float>> trainingSnapshot;   // copied for trainer thread
    std::vector<float> navClip;
    juce::String navPath;
    std::atomic<double> navPosition { 0.0 };
    std::atomic<bool> navEncodePending { false };

    // ---- playback ---------------------------------------------------------------
    std::shared_ptr<const std::vector<float>> playbackAudio;  // swapped by render thread
    std::shared_ptr<const std::vector<float>> voiceBuffer;    // audio-thread copy
    juce::SpinLock playbackLock;
    std::atomic<bool> renderDirty { false };

    struct Voice
    {
        bool active = false;
        int pos = 0;
        float env = 0.0f;        // linear envelope for click-free start/stop
        float envTarget = 0.0f;
        bool held = false;
    } voice;

    std::atomic<bool> noteOnRequest { false }, noteOffRequest { false };
    std::atomic<bool> midiLearnArmed { false };

    // ---- post FX -------------------------------------------------------------------
    juce::dsp::StateVariableTPTFilter<float> filter;
    juce::dsp::Compressor<float> compressor;
    juce::dsp::Gain<float> outputGain;
    double currentSampleRate = 44100.0;

    // cached raw parameter pointers (audio thread reads)
    std::atomic<float>* pMode = nullptr;
    std::atomic<float>* pTriggerNote = nullptr;
    std::atomic<float>* pFilterType = nullptr;
    std::atomic<float>* pFilterCutoff = nullptr;
    std::atomic<float>* pFilterRes = nullptr;
    std::atomic<float>* pCompOn = nullptr;
    std::atomic<float>* pCompThresh = nullptr;
    std::atomic<float>* pCompRatio = nullptr;
    std::atomic<float>* pCompAttack = nullptr;
    std::atomic<float>* pCompRelease = nullptr;
    std::atomic<float>* pOutGain = nullptr;
    std::atomic<float>* pLatent[kMaxLatentDims] = {};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (WaveNetSynthProcessor)
};

} // namespace bbwn
