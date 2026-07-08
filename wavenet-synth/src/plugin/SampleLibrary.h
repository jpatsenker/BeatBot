// Loads audio files (or whole directories) into mono float clips resampled
// to the model sample rate. JUCE-dependent; the ML core never sees files.
#pragma once

#include <juce_audio_formats/juce_audio_formats.h>

#include <vector>

namespace bbwn
{

class SampleLibrary
{
public:
    SampleLibrary() { formatManager.registerBasicFormats(); }

    struct Clip
    {
        juce::String name, path;
        std::vector<float> audio;   // mono, at libraryRate
    };

    // Returns true if the file was decoded and added.
    bool addFile (const juce::File& file, double targetRate)
    {
        std::unique_ptr<juce::AudioFormatReader> reader (formatManager.createReaderFor (file));
        if (reader == nullptr || reader->lengthInSamples <= 0)
            return false;

        juce::AudioBuffer<float> buf ((int) reader->numChannels, (int) reader->lengthInSamples);
        if (! reader->read (&buf, 0, (int) reader->lengthInSamples, 0, true, true))
            return false;

        // mix to mono
        std::vector<float> mono ((size_t) buf.getNumSamples(), 0.0f);
        const float chGain = 1.0f / (float) buf.getNumChannels();
        for (int c = 0; c < buf.getNumChannels(); ++c)
        {
            const float* src = buf.getReadPointer (c);
            for (int i = 0; i < buf.getNumSamples(); ++i)
                mono[(size_t) i] += src[i] * chGain;
        }

        Clip clip;
        clip.name = file.getFileName();
        clip.path = file.getFullPathName();
        clip.audio = resample (mono, reader->sampleRate, targetRate);
        if (clip.audio.empty())
            return false;

        clips.push_back (std::move (clip));
        return true;
    }

    // Recursively adds every decodable audio file below `dir`.
    int addDirectory (const juce::File& dir, double targetRate)
    {
        int added = 0;
        for (const auto& entry : juce::RangedDirectoryIterator (
                 dir, true, "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.ogg", juce::File::findFiles))
            if (addFile (entry.getFile(), targetRate))
                ++added;
        return added;
    }

    void clear() { clips.clear(); }
    int size() const { return (int) clips.size(); }
    const Clip& operator[] (int i) const { return clips[(size_t) i]; }

    std::vector<std::vector<float>> audioOnly() const
    {
        std::vector<std::vector<float>> out;
        out.reserve (clips.size());
        for (const auto& c : clips)
            out.push_back (c.audio);
        return out;
    }

    juce::StringArray paths() const
    {
        juce::StringArray out;
        for (const auto& c : clips)
            out.add (c.path);
        return out;
    }

    static std::vector<float> resample (const std::vector<float>& in,
                                        double srcRate, double dstRate)
    {
        if (in.empty())
            return {};
        if (std::abs (srcRate - dstRate) < 1.0)
            return in;

        const double ratio = srcRate / dstRate;
        const auto outLen = (size_t) std::floor ((double) in.size() / ratio);
        std::vector<float> out (outLen, 0.0f);
        juce::LagrangeInterpolator interp;
        interp.process (ratio, in.data(), out.data(), (int) outLen,
                        (int) in.size(), 0);
        return out;
    }

private:
    juce::AudioFormatManager formatManager;
    std::vector<Clip> clips;
};

} // namespace bbwn
