// A single WaveNet autoencoder stage.
//
// Encoder: 1x1 conv (inCh -> C) -> B gated residual blocks with doubling
//          dilation -> flatten -> Dense -> tanh => latent in [-1, 1]^D
// Decoder: Dense (D -> C*W) -> B gated residual blocks -> 1x1 conv (C -> inCh)
//
// The tanh-bounded latent is what makes the "knobs in [-1,1]" UI and the
// stacking of stages well-defined: stage k+1 consumes sequences of stage-k
// latents, which are guaranteed to live in [-1,1].
#pragma once

#include "Layers.h"

namespace bbwn
{

struct AEConfig
{
    int inCh = 1;        // 1 for audio, latentDim for higher stages
    int width = 1024;    // window length in frames (or embeddings)
    int channels = 24;   // conv channels
    int blocks = 6;      // gated residual blocks per coder
    int latentDim = 8;
};

class MetalBackend;   // GPU training backend; needs direct layer access

class WaveNetAutoencoder
{
public:
    friend class MetalBackend;

    void init (const AEConfig& cfg_, std::mt19937& rng)
    {
        cfg = cfg_;
        encIn.init (cfg.inCh, cfg.channels, 1, 1, rng);
        decOut.init (cfg.channels, cfg.inCh, 1, 1, rng);
        encBlocks.resize ((size_t) cfg.blocks);
        decBlocks.resize ((size_t) cfg.blocks);
        for (int b = 0; b < cfg.blocks; ++b)
        {
            const int dil = 1 << (b % 10);   // 1,2,4,... capped to keep RF sane
            encBlocks[(size_t) b].init (cfg.channels, dil, rng);
            decBlocks[(size_t) b].init (cfg.channels, dil, rng);
        }
        const int flat = cfg.channels * cfg.width;
        encDense.init (flat, cfg.latentDim, rng);
        decDense.init (cfg.latentDim, flat, rng);
    }

    // ---- inference -------------------------------------------------------
    void encode (const Tensor& x, std::vector<float>& z)
    {
        assert (x.ch == cfg.inCh && x.len == cfg.width);
        encIn.forward (x, encAct0);
        const Tensor* cur = &encAct0;
        encActs.resize ((size_t) cfg.blocks);
        for (int b = 0; b < cfg.blocks; ++b)
        {
            encBlocks[(size_t) b].forward (*cur, encActs[(size_t) b]);
            cur = &encActs[(size_t) b];
        }
        encDense.forward (cur->d, preZ);
        z.resize ((size_t) cfg.latentDim);
        for (int i = 0; i < cfg.latentDim; ++i)
            z[(size_t) i] = std::tanh (preZ[(size_t) i]);
        lastZ = z;
    }

    void decode (const std::vector<float>& z, Tensor& y)
    {
        assert ((int) z.size() == cfg.latentDim);
        decDense.forward (z, decFlat);
        decAct0.resize (cfg.channels, cfg.width);
        decAct0.d.assign (decFlat.begin(), decFlat.end());
        const Tensor* cur = &decAct0;
        decActs.resize ((size_t) cfg.blocks);
        for (int b = 0; b < cfg.blocks; ++b)
        {
            decBlocks[(size_t) b].forward (*cur, decActs[(size_t) b]);
            cur = &decActs[(size_t) b];
        }
        decOut.forward (*cur, y);
    }

    // ---- training --------------------------------------------------------
    // Full forward + backward for one window; accumulates gradients and
    // returns the MSE reconstruction loss. Caller runs the optimizer step.
    float accumulateGradients (const Tensor& x)
    {
        std::vector<float> z;
        encode (x, z);
        Tensor y;
        decode (z, y);

        // MSE loss and its gradient
        const float n = (float) y.d.size();
        Tensor dy (y.ch, y.len);
        float loss = 0.0f;
        for (size_t i = 0; i < y.d.size(); ++i)
        {
            const float e = y.d[i] - x.d[i];
            loss += e * e;
            dy.d[i] = 2.0f * e / n;
        }
        loss /= n;

        // ---- backward through decoder ----
        Tensor cur;
        decOut.backward (dy, cur);
        for (int b = cfg.blocks - 1; b >= 0; --b)
        {
            Tensor prev;
            decBlocks[(size_t) b].backward (cur, prev);
            cur = std::move (prev);
        }
        std::vector<float> dz;
        decDense.backward (cur.d, dz);

        // ---- backward through latent tanh ----
        for (int i = 0; i < cfg.latentDim; ++i)
        {
            const float th = lastZ[(size_t) i];
            dz[(size_t) i] *= (1.0f - th * th);
        }

        // ---- backward through encoder ----
        std::vector<float> dflat;
        encDense.backward (dz, dflat);
        Tensor dcur (cfg.channels, cfg.width);
        dcur.d.assign (dflat.begin(), dflat.end());
        for (int b = cfg.blocks - 1; b >= 0; --b)
        {
            Tensor prev;
            encBlocks[(size_t) b].backward (dcur, prev);
            dcur = std::move (prev);
        }
        Tensor dxUnused;
        encIn.backward (dcur, dxUnused);

        return loss;
    }

    // Loss without gradient accumulation (used for evaluation / grad checks).
    float accumulateGradientsLossOnly (const Tensor& x)
    {
        std::vector<float> z;
        encode (x, z);
        Tensor y;
        decode (z, y);
        float loss = 0.0f;
        for (size_t i = 0; i < y.d.size(); ++i)
        {
            const float e = y.d[i] - x.d[i];
            loss += e * e;
        }
        return loss / (float) y.d.size();
    }

    std::vector<Param*> params()
    {
        std::vector<Param*> out;
        encIn.collectParams (out);
        for (auto& b : encBlocks) b.collectParams (out);
        encDense.collectParams (out);
        decDense.collectParams (out);
        for (auto& b : decBlocks) b.collectParams (out);
        decOut.collectParams (out);
        return out;
    }

    const AEConfig& config() const { return cfg; }

private:
    AEConfig cfg;
    Conv1d encIn, decOut;
    std::vector<GatedResBlock> encBlocks, decBlocks;
    Dense encDense, decDense;

    // forward caches
    Tensor encAct0, decAct0;
    std::vector<Tensor> encActs, decActs;
    std::vector<float> preZ, decFlat, lastZ;
};

} // namespace bbwn
