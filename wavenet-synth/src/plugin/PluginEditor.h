#pragma once

#include "PluginProcessor.h"

namespace bbwn
{

// Waveform view of the navigation clip with a draggable highlight showing
// which region sits inside the inner WaveNet's context window. Dragging the
// highlight encodes that region and moves the latent knobs to match.
class SamplerView : public juce::Component
{
public:
    explicit SamplerView (WaveNetSynthProcessor& p) : proc (p) {}

    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override { drag (e); }
    void mouseDrag (const juce::MouseEvent& e) override { drag (e); }

private:
    void drag (const juce::MouseEvent& e);
    WaveNetSynthProcessor& proc;
};

class WaveNetSynthEditor : public juce::AudioProcessorEditor,
                           private juce::Timer
{
public:
    explicit WaveNetSynthEditor (WaveNetSynthProcessor&);
    ~WaveNetSynthEditor() override = default;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;
    void configureArchSlider (juce::Slider& s, juce::Label& l, const juce::String& name,
                              double min, double max, double step, double value,
                              std::function<void (double)> apply);
    void pushConfigToProcessor();

    WaveNetSynthProcessor& proc;

    // sample library
    juce::TextButton loadFilesButton { "Load Sample(s)..." },
                     loadDirButton { "Load Folder..." },
                     clearSamplesButton { "Clear" };
    juce::Label sampleInfoLabel;

    // architecture / training
    juce::Slider levelsSlider, windowSlider, seqLenSlider, latentDimSlider,
                 channelsSlider, blocksSlider, epochsSlider, batchSlider,
                 lrSlider, targetLossSlider;
    juce::Label levelsLabel, windowLabel, seqLenLabel, latentDimLabel,
                channelsLabel, blocksLabel, epochsLabel, batchLabel,
                lrLabel, targetLossLabel;
    juce::TextButton trainButton { "Train" };
    juce::ToggleButton metalButton { "M" };   // Metal GPU training on/off
    double progressValue = 0.0;
    juce::ProgressBar progressBar { progressValue };
    juce::Label trainStatusLabel;

    // latent knobs
    juce::Slider latentKnobs[kMaxLatentDims];
    juce::Label latentLabels[kMaxLatentDims];
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment>
        latentAttachments[kMaxLatentDims];
    juce::TextButton resetLatentsButton { "Reset to 0" };

    // sampler
    SamplerView samplerView { proc };
    juce::TextButton loadNavButton { "Load Nav File..." };

    // playback
    juce::ComboBox modeBox;
    juce::Slider triggerNoteSlider;
    juce::TextButton midiLearnButton { "MIDI Learn" };
    struct HoldButton : juce::TextButton
    {
        using juce::TextButton::TextButton;
        std::function<void (bool)> onHold;
        void mouseDown (const juce::MouseEvent& e) override
        {
            juce::TextButton::mouseDown (e);
            if (onHold) onHold (true);
        }
        void mouseUp (const juce::MouseEvent& e) override
        {
            juce::TextButton::mouseUp (e);
            if (onHold) onHold (false);
        }
    };
    HoldButton auditionButton { "Play (hold)" };
    juce::Label modeLabel, noteLabel;

    // FX
    juce::ComboBox filterTypeBox;
    juce::Slider cutoffKnob, resKnob, threshKnob, ratioKnob, attackKnob, releaseKnob, gainKnob;
    juce::ToggleButton compOnButton { "Compressor" };
    juce::Label cutoffLabel, resLabel, threshLabel, ratioLabel, attackLabel, releaseLabel, gainLabel,
                filterLabel;

    // state
    juce::TextButton importButton { "Import State..." }, exportButton { "Export State..." };
    juce::TextButton saveLogButton { "Save Log..." };

    std::unique_ptr<juce::FileChooser> chooser;

    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ComboAtt  = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;
    std::unique_ptr<ComboAtt> modeAtt, filterTypeAtt;
    std::unique_ptr<SliderAtt> triggerNoteAtt, cutoffAtt, resAtt, threshAtt, ratioAtt,
                               attackAtt, releaseAtt, gainAtt;
    std::unique_ptr<ButtonAtt> compOnAtt;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (WaveNetSynthEditor)
};

} // namespace bbwn
