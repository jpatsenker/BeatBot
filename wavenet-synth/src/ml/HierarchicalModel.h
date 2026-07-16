// The nested stack of WaveNet autoencoders.
//
// Stage 0 autoencodes raw audio windows of `windowSize` frames down to a
// `latentDim` embedding. Stage k (k >= 1) autoencodes sequences of `seqLen`
// consecutive stage-(k-1) embeddings down to another latentDim embedding.
// With L stages the innermost latent therefore summarises
// windowSize * seqLen^(L-1) audio frames, and decoding runs all decoders
// outward-in-to-out to produce that many frames of audio.
#pragma once

#include "WaveNetAutoencoder.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>

namespace bbwn
{

struct HierConfig
{
    int windowSize = 1024;  // audio frames per stage-0 window
    int seqLen     = 8;     // embeddings per window for stages >= 1
    int levels     = 3;     // number of nested autoencoders
    int channels   = 24;    // conv channels in every stage
    int blocks     = 4;     // gated residual blocks per encoder/decoder
    int latentDim  = 8;     // embedding size (also the number of UI knobs)

    // training
    float learningRate = 1e-3f;
    float targetLoss   = 1e-4f;   // per-stage convergence threshold (MSE)
    int   maxEpochs    = 300;
    int   batchSize    = 8;
    int   maxWindows   = 2048;    // dataset cap per stage, for bounded training time

    double sampleRate = 44100.0;  // rate the model was trained at

    bool operator== (const HierConfig& o) const
    {
        return windowSize == o.windowSize && seqLen == o.seqLen && levels == o.levels
            && channels == o.channels && blocks == o.blocks && latentDim == o.latentDim;
    }
};

class HierarchicalModel
{
public:
    void init (const HierConfig& cfg_, uint32_t seed = 0x5eed)
    {
        cfg = cfg_;
        std::mt19937 rng (seed);
        nets.clear();
        for (int level = 0; level < cfg.levels; ++level)
        {
            AEConfig ac;
            ac.inCh      = (level == 0 ? 1 : cfg.latentDim);
            ac.width     = (level == 0 ? cfg.windowSize : cfg.seqLen);
            ac.channels  = cfg.channels;
            ac.blocks    = cfg.blocks;
            ac.latentDim = cfg.latentDim;
            nets.push_back (std::make_unique<WaveNetAutoencoder>());
            nets.back()->init (ac, rng);
        }
        trained = false;
    }

    const HierConfig& config() const { return cfg; }
    bool isTrained() const { return trained; }
    void setTrained (bool t) { trained = t; }
    int numLevels() const { return (int) nets.size(); }
    WaveNetAutoencoder& net (int level) { return *nets[(size_t) level]; }

    // Total audio frames covered by the innermost latent.
    int contextSamples() const
    {
        int n = cfg.windowSize;
        for (int i = 1; i < cfg.levels; ++i)
            n *= cfg.seqLen;
        return n;
    }

    // ---- decode: inner latent -> audio ----------------------------------
    std::vector<float> decodeToAudio (const std::vector<float>& innerZ)
    {
        std::vector<float> audio;
        audio.reserve ((size_t) contextSamples());
        decodeRecursive ((int) nets.size() - 1, innerZ, audio);
        return audio;
    }

    // ---- encode: audio (exactly contextSamples() frames) -> inner latent -
    std::vector<float> encodeAudio (const float* audio, int numSamples)
    {
        assert (numSamples == contextSamples());
        (void) numSamples;

        // stage 0: consecutive windows -> embedding sequence
        const int numWin = contextSamples() / cfg.windowSize;
        std::vector<std::vector<float>> embs ((size_t) numWin);
        Tensor win (1, cfg.windowSize);
        for (int w = 0; w < numWin; ++w)
        {
            std::memcpy (win.d.data(), audio + (size_t) w * (size_t) cfg.windowSize,
                         sizeof (float) * (size_t) cfg.windowSize);
            nets[0]->encode (win, embs[(size_t) w]);
        }

        // stages 1..L-1: group seqLen embeddings, encode again
        for (int level = 1; level < cfg.levels; ++level)
        {
            const int groups = (int) embs.size() / cfg.seqLen;
            std::vector<std::vector<float>> next ((size_t) groups);
            Tensor seq (cfg.latentDim, cfg.seqLen);
            for (int gIdx = 0; gIdx < groups; ++gIdx)
            {
                for (int s = 0; s < cfg.seqLen; ++s)
                    for (int d = 0; d < cfg.latentDim; ++d)
                        seq.at (d, s) = embs[(size_t) (gIdx * cfg.seqLen + s)][(size_t) d];
                nets[(size_t) level]->encode (seq, next[(size_t) gIdx]);
            }
            embs = std::move (next);
        }
        return embs.empty() ? std::vector<float> ((size_t) cfg.latentDim, 0.0f) : embs[0];
    }

    // ---- serialization ---------------------------------------------------
    // Binary blob: magic, version, config, then every Param::w of every stage
    // in deterministic order.
    void save (std::vector<uint8_t>& out)
    {
        out.clear();
        auto put = [&out] (const void* p, size_t n)
        {
            const auto* b = (const uint8_t*) p;
            out.insert (out.end(), b, b + n);
        };
        const char magic[4] = { 'B', 'B', 'W', 'N' };
        const uint32_t version = 1;
        put (magic, 4);
        put (&version, 4);
        put (&cfg, sizeof (HierConfig));
        const uint8_t tr = trained ? 1 : 0;
        put (&tr, 1);
        for (auto& n : nets)
            for (auto* p : n->params())
            {
                const uint64_t sz = (uint64_t) p->w.size();
                put (&sz, 8);
                put (p->w.data(), sz * sizeof (float));
            }
    }

    bool load (const uint8_t* data, size_t size)
    {
        size_t pos = 0;
        auto get = [&] (void* p, size_t n) -> bool
        {
            if (pos + n > size) return false;
            std::memcpy (p, data + pos, n);
            pos += n;
            return true;
        };
        char magic[4]; uint32_t version = 0;
        if (! get (magic, 4) || std::memcmp (magic, "BBWN", 4) != 0) return false;
        if (! get (&version, 4) || version != 1) return false;
        HierConfig loaded;
        if (! get (&loaded, sizeof (HierConfig))) return false;
        uint8_t tr = 0;
        if (! get (&tr, 1)) return false;

        init (loaded);
        for (auto& n : nets)
            for (auto* p : n->params())
            {
                uint64_t sz = 0;
                if (! get (&sz, 8) || sz != (uint64_t) p->w.size()) return false;
                if (! get (p->w.data(), sz * sizeof (float))) return false;
            }
        trained = (tr != 0);
        return true;
    }

    bool saveToFile (const std::string& path)
    {
        std::vector<uint8_t> blob;
        save (blob);
        std::ofstream f (path, std::ios::binary);
        if (! f) return false;
        f.write ((const char*) blob.data(), (std::streamsize) blob.size());
        return f.good();
    }

    bool loadFromFile (const std::string& path)
    {
        std::ifstream f (path, std::ios::binary | std::ios::ate);
        if (! f) return false;
        const auto size = (size_t) f.tellg();
        f.seekg (0);
        std::vector<uint8_t> blob (size);
        if (! f.read ((char*) blob.data(), (std::streamsize) size)) return false;
        return load (blob.data(), blob.size());
    }

private:
    void decodeRecursive (int level, const std::vector<float>& z, std::vector<float>& audio)
    {
        Tensor y;
        nets[(size_t) level]->decode (z, y);
        if (level == 0)
        {
            // y is 1 x windowSize of audio frames
            audio.insert (audio.end(), y.d.begin(), y.d.end());
            return;
        }
        // y is latentDim x seqLen: each column is an embedding for level-1
        std::vector<float> sub ((size_t) cfg.latentDim);
        for (int s = 0; s < cfg.seqLen; ++s)
        {
            for (int d = 0; d < cfg.latentDim; ++d)
                sub[(size_t) d] = std::clamp (y.at (d, s), -1.0f, 1.0f);
            decodeRecursive (level - 1, sub, audio);
        }
    }

    HierConfig cfg;
    std::vector<std::unique_ptr<WaveNetAutoencoder>> nets;
    bool trained = false;
};

} // namespace bbwn
