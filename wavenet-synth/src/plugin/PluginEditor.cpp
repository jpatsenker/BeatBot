#include "PluginEditor.h"

namespace bbwn
{

// ---------------------------------------------------------------------------
// SamplerView
void SamplerView::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat();
    g.setColour (juce::Colour (0xff1a1a22));
    g.fillRoundedRectangle (r, 4.0f);

    const auto& clip = proc.getNavClip();
    if (clip.empty())
    {
        g.setColour (juce::Colours::grey);
        g.drawText ("Load an audio file to scrub the inner WaveNet's context window",
                    getLocalBounds(), juce::Justification::centred);
        return;
    }

    // min/max waveform per pixel column
    g.setColour (juce::Colour (0xff5a8dee));
    const int w = juce::jmax (1, getWidth());
    const float midY = r.getCentreY();
    const float halfH = r.getHeight() * 0.45f;
    const double samplesPerPx = (double) clip.size() / (double) w;
    for (int x = 0; x < w; ++x)
    {
        const auto s0 = (size_t) (x * samplesPerPx);
        const auto s1 = juce::jmin (clip.size(), (size_t) ((x + 1) * samplesPerPx) + 1);
        float lo = 0.0f, hi = 0.0f;
        for (size_t s = s0; s < s1; ++s)
        {
            lo = juce::jmin (lo, clip[s]);
            hi = juce::jmax (hi, clip[s]);
        }
        g.drawVerticalLine (x, midY - hi * halfH, midY - lo * halfH);
    }

    // context window highlight
    const int context = proc.modelContextSamples();
    if (context > 0 && proc.isModelTrained())
    {
        const double frac = juce::jmin (1.0, (double) context / (double) clip.size());
        const double maxStartFrac = 1.0 - frac;
        const double startFrac = proc.getNavPosition() * maxStartFrac;
        juce::Rectangle<float> win ((float) (startFrac * getWidth()), 0.0f,
                                    (float) (frac * getWidth()), (float) getHeight());
        g.setColour (juce::Colours::white.withAlpha (0.18f));
        g.fillRect (win);
        g.setColour (juce::Colours::white.withAlpha (0.6f));
        g.drawRect (win, 1.5f);
    }
    else
    {
        g.setColour (juce::Colours::grey);
        g.drawText ("train a model to enable navigation", getLocalBounds().reduced (4),
                    juce::Justification::bottomRight);
    }
}

void SamplerView::drag (const juce::MouseEvent& e)
{
    const auto& clip = proc.getNavClip();
    const int context = proc.modelContextSamples();
    if (clip.empty() || context <= 0 || ! proc.isModelTrained())
        return;

    // centre the context window on the mouse
    const double frac = juce::jmin (1.0, (double) context / (double) clip.size());
    const double maxStartFrac = juce::jmax (1e-9, 1.0 - frac);
    const double centreFrac = (double) e.x / (double) juce::jmax (1, getWidth());
    const double startFrac = juce::jlimit (0.0, 1.0, (centreFrac - frac * 0.5) / maxStartFrac);
    proc.setNavPosition (startFrac);
    repaint();
}

// ---------------------------------------------------------------------------
// editor
WaveNetSynthEditor::WaveNetSynthEditor (WaveNetSynthProcessor& p)
    : AudioProcessorEditor (p), proc (p)
{
    setSize (1000, 780);

    auto& cfg = proc.pendingConfig();

    // ---- samples ----------------------------------------------------------
    addAndMakeVisible (loadFilesButton);
    loadFilesButton.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> (
            "Load sample(s)", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.ogg");
        chooser->launchAsync (juce::FileBrowserComponent::openMode
                              | juce::FileBrowserComponent::canSelectFiles
                              | juce::FileBrowserComponent::canSelectMultipleItems,
            [this] (const juce::FileChooser& fc)
            {
                for (const auto& f : fc.getResults())
                    proc.loadSampleFile (f);
            });
    };
    addAndMakeVisible (loadDirButton);
    loadDirButton.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> ("Load sample folder", juce::File());
        chooser->launchAsync (juce::FileBrowserComponent::openMode
                              | juce::FileBrowserComponent::canSelectDirectories,
            [this] (const juce::FileChooser& fc)
            {
                if (fc.getResult().isDirectory())
                    proc.loadSampleDirectory (fc.getResult());
            });
    };
    addAndMakeVisible (clearSamplesButton);
    clearSamplesButton.onClick = [this] { proc.clearSamples(); };
    addAndMakeVisible (sampleInfoLabel);
    sampleInfoLabel.setColour (juce::Label::textColourId, juce::Colours::lightgrey);

    // ---- architecture -----------------------------------------------------
    configureArchSlider (levelsSlider, levelsLabel, "Nested levels", 1, 5, 1,
                         cfg.levels, [this] (double v) { proc.pendingConfig().levels = (int) v; });
    configureArchSlider (windowSlider, windowLabel, "Window (frames)", 128, 4096, 128,
                         cfg.windowSize, [this] (double v) { proc.pendingConfig().windowSize = (int) v; });
    configureArchSlider (seqLenSlider, seqLenLabel, "Embeds / window", 2, 16, 1,
                         cfg.seqLen, [this] (double v) { proc.pendingConfig().seqLen = (int) v; });
    configureArchSlider (latentDimSlider, latentDimLabel, "Latent dims", 1, kMaxLatentDims, 1,
                         cfg.latentDim, [this] (double v) { proc.pendingConfig().latentDim = (int) v; });
    configureArchSlider (channelsSlider, channelsLabel, "Conv channels", 4, 64, 4,
                         cfg.channels, [this] (double v) { proc.pendingConfig().channels = (int) v; });
    configureArchSlider (blocksSlider, blocksLabel, "WaveNet blocks", 1, 10, 1,
                         cfg.blocks, [this] (double v) { proc.pendingConfig().blocks = (int) v; });
    configureArchSlider (epochsSlider, epochsLabel, "Max epochs", 10, 2000, 10,
                         cfg.maxEpochs, [this] (double v) { proc.pendingConfig().maxEpochs = (int) v; });
    configureArchSlider (batchSlider, batchLabel, "Batch size", 1, 64, 1,
                         cfg.batchSize, [this] (double v) { proc.pendingConfig().batchSize = (int) v; });

    configureArchSlider (lrSlider, lrLabel, "Learning rate", 1e-5, 1e-2, 0.0,
                         cfg.learningRate, [this] (double v) { proc.pendingConfig().learningRate = (float) v; });
    lrSlider.setSliderStyle (juce::Slider::LinearBar);
    lrSlider.setSkewFactorFromMidPoint (1e-3);
    lrSlider.setNumDecimalPlacesToDisplay (5);
    configureArchSlider (targetLossSlider, targetLossLabel, "Target loss", 1e-6, 1e-2, 0.0,
                         cfg.targetLoss, [this] (double v) { proc.pendingConfig().targetLoss = (float) v; });
    targetLossSlider.setSliderStyle (juce::Slider::LinearBar);
    targetLossSlider.setSkewFactorFromMidPoint (1e-4);
    targetLossSlider.setNumDecimalPlacesToDisplay (6);

    addAndMakeVisible (trainButton);
    trainButton.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff2d6a4f));
    trainButton.onClick = [this]
    {
        if (proc.getTrainStatus().active)
            proc.cancelTraining();
        else
            proc.startTraining();
    };
    addAndMakeVisible (metalButton);
    metalButton.setToggleState (proc.getUseMetal(), juce::dontSendNotification);
    metalButton.setTooltip ("Metal GPU batch-parallel training. "
                            "Untick for single-threaded CPU mode (debugging).");
    metalButton.onClick = [this] { proc.setUseMetal (metalButton.getToggleState()); };

    addAndMakeVisible (progressBar);
    addAndMakeVisible (trainStatusLabel);
    trainStatusLabel.setColour (juce::Label::textColourId, juce::Colours::lightgrey);

    // ---- latent knobs ------------------------------------------------------
    for (int i = 0; i < kMaxLatentDims; ++i)
    {
        auto& k = latentKnobs[i];
        addAndMakeVisible (k);
        k.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        k.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 56, 16);
        k.setNumDecimalPlacesToDisplay (2);
        latentAttachments[i] = std::make_unique<SliderAtt> (
            proc.apvts, "latent" + juce::String (i), k);
        addAndMakeVisible (latentLabels[i]);
        latentLabels[i].setText ("L" + juce::String (i + 1), juce::dontSendNotification);
        latentLabels[i].setJustificationType (juce::Justification::centred);
        latentLabels[i].setFont (juce::FontOptions (12.0f));
    }
    addAndMakeVisible (resetLatentsButton);
    resetLatentsButton.onClick = [this]
    {
        for (int i = 0; i < kMaxLatentDims; ++i)
            if (auto* param = proc.apvts.getParameter ("latent" + juce::String (i)))
                param->setValueNotifyingHost (param->convertTo0to1 (0.0f));
    };

    // ---- sampler -----------------------------------------------------------
    addAndMakeVisible (samplerView);
    addAndMakeVisible (loadNavButton);
    loadNavButton.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> (
            "Load navigation audio", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.ogg");
        chooser->launchAsync (juce::FileBrowserComponent::openMode
                              | juce::FileBrowserComponent::canSelectFiles,
            [this] (const juce::FileChooser& fc)
            {
                if (fc.getResult().existsAsFile())
                    proc.loadNavFile (fc.getResult());
                samplerView.repaint();
            });
    };

    // ---- playback ------------------------------------------------------------
    addAndMakeVisible (modeBox);
    modeBox.addItemList ({ "Trigger", "Gate", "Loop" }, 1);
    modeAtt = std::make_unique<ComboAtt> (proc.apvts, "playMode", modeBox);
    addAndMakeVisible (modeLabel);
    modeLabel.setText ("Mode", juce::dontSendNotification);

    addAndMakeVisible (triggerNoteSlider);
    triggerNoteSlider.setSliderStyle (juce::Slider::IncDecButtons);
    triggerNoteSlider.setTextBoxStyle (juce::Slider::TextBoxLeft, false, 60, 20);
    triggerNoteAtt = std::make_unique<SliderAtt> (proc.apvts, "triggerNote", triggerNoteSlider);
    addAndMakeVisible (noteLabel);
    noteLabel.setText ("Trigger note", juce::dontSendNotification);

    addAndMakeVisible (midiLearnButton);
    midiLearnButton.onClick = [this] { proc.armMidiLearn(); };

    addAndMakeVisible (auditionButton);
    auditionButton.onHold = [this] (bool down) { proc.audition (down); };

    // ---- FX ----------------------------------------------------------------
    auto knob = [this] (juce::Slider& s, juce::Label& l, const juce::String& name)
    {
        addAndMakeVisible (s);
        s.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
        s.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 62, 16);
        addAndMakeVisible (l);
        l.setText (name, juce::dontSendNotification);
        l.setJustificationType (juce::Justification::centred);
        l.setFont (juce::FontOptions (12.0f));
    };

    addAndMakeVisible (filterTypeBox);
    filterTypeBox.addItemList ({ "Off", "Low-pass", "High-pass", "Band-pass" }, 1);
    filterTypeAtt = std::make_unique<ComboAtt> (proc.apvts, "filterType", filterTypeBox);
    addAndMakeVisible (filterLabel);
    filterLabel.setText ("Filter", juce::dontSendNotification);

    knob (cutoffKnob, cutoffLabel, "Cutoff");
    cutoffAtt = std::make_unique<SliderAtt> (proc.apvts, "filterCutoff", cutoffKnob);
    knob (resKnob, resLabel, "Res");
    resAtt = std::make_unique<SliderAtt> (proc.apvts, "filterRes", resKnob);

    addAndMakeVisible (compOnButton);
    compOnAtt = std::make_unique<ButtonAtt> (proc.apvts, "compOn", compOnButton);
    knob (threshKnob, threshLabel, "Thresh");
    threshAtt = std::make_unique<SliderAtt> (proc.apvts, "compThreshold", threshKnob);
    knob (ratioKnob, ratioLabel, "Ratio");
    ratioAtt = std::make_unique<SliderAtt> (proc.apvts, "compRatio", ratioKnob);
    knob (attackKnob, attackLabel, "Attack");
    attackAtt = std::make_unique<SliderAtt> (proc.apvts, "compAttack", attackKnob);
    knob (releaseKnob, releaseLabel, "Release");
    releaseAtt = std::make_unique<SliderAtt> (proc.apvts, "compRelease", releaseKnob);
    knob (gainKnob, gainLabel, "Out Gain");
    gainAtt = std::make_unique<SliderAtt> (proc.apvts, "outputGain", gainKnob);

    // ---- state --------------------------------------------------------------
    addAndMakeVisible (importButton);
    importButton.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> (
            "Import synth state", juce::File(),
            "*" + juce::String (WaveNetSynthProcessor::stateFileExtension));
        chooser->launchAsync (juce::FileBrowserComponent::openMode
                              | juce::FileBrowserComponent::canSelectFiles,
            [this] (const juce::FileChooser& fc)
            {
                if (fc.getResult().existsAsFile())
                    proc.importStateFile (fc.getResult());
            });
    };
    addAndMakeVisible (exportButton);
    exportButton.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> (
            "Export synth state", juce::File(),
            "*" + juce::String (WaveNetSynthProcessor::stateFileExtension));
        chooser->launchAsync (juce::FileBrowserComponent::saveMode
                              | juce::FileBrowserComponent::canSelectFiles,
            [this] (const juce::FileChooser& fc)
            {
                auto f = fc.getResult();
                if (f == juce::File()) return;
                if (! f.hasFileExtension (WaveNetSynthProcessor::stateFileExtension + 1))
                    f = f.withFileExtension (WaveNetSynthProcessor::stateFileExtension);
                proc.exportStateFile (f);
            });
    };

    addAndMakeVisible (saveLogButton);
    saveLogButton.setTooltip ("Save the diagnostic log (backend selection, Metal errors, "
                              "training progress, file I/O) to a text file");
    saveLogButton.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> (
            "Save diagnostic log",
            juce::File::getSpecialLocation (juce::File::userDesktopDirectory)
                .getChildFile ("beatbot-wavenet-log.txt"),
            "*.txt");
        chooser->launchAsync (juce::FileBrowserComponent::saveMode
                              | juce::FileBrowserComponent::canSelectFiles,
            [this] (const juce::FileChooser& fc)
            {
                auto f = fc.getResult();
                if (f == juce::File()) return;
                if (! f.hasFileExtension ("txt"))
                    f = f.withFileExtension (".txt");
                f.replaceWithText (proc.getLogText());
            });
    };

    startTimerHz (10);
}

void WaveNetSynthEditor::configureArchSlider (juce::Slider& s, juce::Label& l,
                                              const juce::String& name,
                                              double min, double max, double step, double value,
                                              std::function<void (double)> apply)
{
    addAndMakeVisible (s);
    s.setSliderStyle (juce::Slider::IncDecButtons);
    s.setTextBoxStyle (juce::Slider::TextBoxLeft, false, 64, 20);
    s.setRange (min, max, step);
    s.setValue (value, juce::dontSendNotification);
    s.onValueChange = [&s, apply = std::move (apply)] { apply (s.getValue()); };
    addAndMakeVisible (l);
    l.setText (name, juce::dontSendNotification);
    l.setFont (juce::FontOptions (12.0f));
    l.setColour (juce::Label::textColourId, juce::Colours::lightgrey);
}

void WaveNetSynthEditor::paint (juce::Graphics& g)
{
    g.fillAll (juce::Colour (0xff23232b));
    g.setColour (juce::Colours::white);
    g.setFont (juce::FontOptions (20.0f, juce::Font::bold));
    g.drawText ("BeatBot WaveNet Synth", 16, 8, 400, 28, juce::Justification::left);

    g.setFont (juce::FontOptions (13.0f, juce::Font::bold));
    g.setColour (juce::Colour (0xff9aa0b4));
    g.drawText ("SAMPLE LIBRARY",        16, 44,  400, 18, juce::Justification::left);
    g.drawText ("ARCHITECTURE / TRAIN",  16, 112, 400, 18, juce::Justification::left);
    g.drawText ("LATENT SPACE",          16, 300, 400, 18, juce::Justification::left);
    g.drawText ("SAMPLER NAVIGATION",    16, 496, 400, 18, juce::Justification::left);
    g.drawText ("PLAYBACK",              16, 636, 400, 18, juce::Justification::left);
    g.drawText ("OUTPUT FX",             430, 636, 400, 18, juce::Justification::left);
}

void WaveNetSynthEditor::resized()
{
    // sample row
    loadFilesButton.setBounds     (16, 64, 130, 26);
    loadDirButton.setBounds       (152, 64, 120, 26);
    clearSamplesButton.setBounds  (278, 64, 60, 26);
    sampleInfoLabel.setBounds     (348, 64, 630, 26);

    // architecture: 2 rows x 4 cols of IncDec + lr/targetLoss + train controls
    const int ax = 16, ay = 134, cw = 240, ch = 24, gap = 6;
    auto place = [&] (juce::Slider& s, juce::Label& l, int col, int row)
    {
        const int x = ax + col * cw;
        const int y = ay + row * (ch + gap + 14);
        l.setBounds (x, y, cw - 12, 14);
        s.setBounds (x, y + 14, cw - 12, ch);
    };
    place (levelsSlider, levelsLabel, 0, 0);
    place (windowSlider, windowLabel, 1, 0);
    place (seqLenSlider, seqLenLabel, 2, 0);
    place (latentDimSlider, latentDimLabel, 3, 0);
    place (channelsSlider, channelsLabel, 0, 1);
    place (blocksSlider, blocksLabel, 1, 1);
    place (epochsSlider, epochsLabel, 2, 1);
    place (batchSlider, batchLabel, 3, 1);
    place (lrSlider, lrLabel, 0, 2);
    place (targetLossSlider, targetLossLabel, 1, 2);

    trainButton.setBounds    (ax + 2 * cw, ay + 2 * (ch + gap + 14) + 14, 110, ch);
    metalButton.setBounds    (ax + 2 * cw + 116, ay + 2 * (ch + gap + 14) + 14, 44, ch);
    progressBar.setBounds    (ax + 2 * cw + 164, ay + 2 * (ch + gap + 14) + 14, 174, ch);
    trainStatusLabel.setBounds (ax, ay + 3 * (ch + gap + 14) + 2, 960, 18);

    // latent knobs: 16 in two rows of 8
    const int kx = 16, ky = 322, kw = 92, kh = 78;
    for (int i = 0; i < kMaxLatentDims; ++i)
    {
        const int col = i % 8, row = i / 8;
        latentLabels[i].setBounds (kx + col * kw, ky + row * kh, kw - 8, 12);
        latentKnobs[i].setBounds  (kx + col * kw, ky + row * kh + 12, kw - 8, kh - 14);
    }
    resetLatentsButton.setBounds (16 + 8 * kw + 8, ky + 2, 92, 24);

    // sampler
    loadNavButton.setBounds (16, 518, 130, 24);
    samplerView.setBounds   (16, 548, 962, 80);

    // playback
    modeLabel.setBounds        (16, 658, 44, 24);
    modeBox.setBounds          (60, 658, 100, 24);
    noteLabel.setBounds        (16, 690, 84, 24);
    triggerNoteSlider.setBounds (100, 690, 120, 24);
    midiLearnButton.setBounds  (230, 690, 90, 24);
    auditionButton.setBounds   (230, 658, 90, 24);

    // FX row
    const int fy = 658;
    filterLabel.setBounds   (430, fy, 40, 24);
    filterTypeBox.setBounds (470, fy, 100, 24);
    cutoffKnob.setBounds    (580, fy - 4, 64, 76);
    cutoffLabel.setBounds   (580, fy + 72, 64, 12);
    resKnob.setBounds       (648, fy - 4, 64, 76);
    resLabel.setBounds      (648, fy + 72, 64, 12);
    compOnButton.setBounds  (430, fy + 32, 110, 24);
    threshKnob.setBounds    (716, fy - 4, 64, 76);
    threshLabel.setBounds   (716, fy + 72, 64, 12);
    ratioKnob.setBounds     (784, fy - 4, 64, 76);
    ratioLabel.setBounds    (784, fy + 72, 64, 12);
    attackKnob.setBounds    (852, fy - 4, 56, 76);
    attackLabel.setBounds   (852, fy + 72, 56, 12);
    releaseKnob.setBounds   (912, fy - 4, 56, 76);
    releaseLabel.setBounds  (912, fy + 72, 56, 12);
    gainKnob.setBounds      (340, fy - 4, 64, 76);
    gainLabel.setBounds     (340, fy + 72, 64, 12);

    // state + log buttons
    importButton.setBounds (655, 8, 102, 26);
    exportButton.setBounds (765, 8, 102, 26);
    saveLogButton.setBounds (875, 8, 103, 26);
}

void WaveNetSynthEditor::timerCallback()
{
    sampleInfoLabel.setText (proc.sampleSummary(), juce::dontSendNotification);

    const auto st = proc.getTrainStatus();
    if (st.active)
    {
        trainButton.setButtonText ("Cancel");
        const double perLevel = st.maxEpochs > 0 ? (double) st.epoch / st.maxEpochs : 0.0;
        progressValue = juce::jlimit (0.0, 1.0,
            ((double) st.level + perLevel) / juce::jmax (1, st.numLevels));
        trainStatusLabel.setText (
            "training on " + st.backend
            + "  |  stage " + juce::String (st.level + 1) + "/" + juce::String (st.numLevels)
            + "  epoch " + juce::String (st.epoch) + "  loss " + juce::String (st.loss, 6),
            juce::dontSendNotification);
    }
    else
    {
        trainButton.setButtonText ("Train");
        progressValue = proc.isModelTrained() ? 1.0 : 0.0;
        trainStatusLabel.setText (
            proc.isModelTrained()
                ? "model trained - context window: "
                  + juce::String (proc.modelContextSamples()) + " frames, "
                  + juce::String (proc.activeLatentDims()) + " latent dims"
                : (st.cancelled ? "training cancelled" : "no trained model"),
            juce::dontSendNotification);
    }

    const bool lockArch = st.active;
    for (auto* s : { &levelsSlider, &windowSlider, &seqLenSlider, &latentDimSlider,
                     &channelsSlider, &blocksSlider, &epochsSlider, &batchSlider,
                     &lrSlider, &targetLossSlider })
        s->setEnabled (! lockArch);
    loadFilesButton.setEnabled (! lockArch);
    loadDirButton.setEnabled (! lockArch);
    clearSamplesButton.setEnabled (! lockArch);
    importButton.setEnabled (! lockArch);
    metalButton.setEnabled (! lockArch);
    if (! metalButton.isMouseButtonDown())
        metalButton.setToggleState (proc.getUseMetal(), juce::dontSendNotification);

    const int active = proc.isModelTrained() ? proc.activeLatentDims() : 0;
    for (int i = 0; i < kMaxLatentDims; ++i)
    {
        latentKnobs[i].setEnabled (i < active);
        latentKnobs[i].setAlpha (i < active ? 1.0f : 0.35f);
        latentLabels[i].setAlpha (i < active ? 1.0f : 0.35f);
    }

    midiLearnButton.setButtonText (proc.isMidiLearnArmed() ? "press a key..." : "MIDI Learn");
    samplerView.repaint();
}

} // namespace bbwn
