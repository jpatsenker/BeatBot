// Minimal tensor / parameter / optimizer primitives for the WaveNet
// autoencoder core. Header-only, no dependencies beyond the C++17 STL,
// so the same code compiles inside the JUCE plugin and in plain unit tests.
#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace bbwn
{

// A (channels x length) row-major float tensor. Audio is 1 x N,
// embedding sequences are latentDim x seqLen.
struct Tensor
{
    int ch = 0, len = 0;
    std::vector<float> d;

    Tensor() = default;
    Tensor (int channels, int length) { resize (channels, length); }

    void resize (int channels, int length)
    {
        ch = channels; len = length;
        d.assign ((size_t) ch * (size_t) len, 0.0f);
    }

    void zero() { std::fill (d.begin(), d.end(), 0.0f); }

    float&       at (int c, int t)       { return d[(size_t) c * (size_t) len + (size_t) t]; }
    const float& at (int c, int t) const { return d[(size_t) c * (size_t) len + (size_t) t]; }
};

// One learnable parameter block with its gradient and Adam moments.
struct Param
{
    std::vector<float> w, g, m, v;

    void init (size_t n, float scale, std::mt19937& rng)
    {
        std::normal_distribution<float> dist (0.0f, scale);
        w.resize (n); g.assign (n, 0.0f); m.assign (n, 0.0f); v.assign (n, 0.0f);
        for (auto& x : w) x = dist (rng);
    }

    void initZero (size_t n)
    {
        w.assign (n, 0.0f); g.assign (n, 0.0f); m.assign (n, 0.0f); v.assign (n, 0.0f);
    }

    void zeroGrad() { std::fill (g.begin(), g.end(), 0.0f); }
};

// Adam optimizer over a set of Param blocks.
class Adam
{
public:
    void attach (std::vector<Param*> params) { ps = std::move (params); }

    void step (float lr, float gradScale)
    {
        ++t;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow (b1, (float) t);
        const float bc2 = 1.0f - std::pow (b2, (float) t);

        for (auto* p : ps)
        {
            for (size_t i = 0; i < p->w.size(); ++i)
            {
                const float g = p->g[i] * gradScale;
                p->m[i] = b1 * p->m[i] + (1.0f - b1) * g;
                p->v[i] = b2 * p->v[i] + (1.0f - b2) * g * g;
                const float mh = p->m[i] / bc1;
                const float vh = p->v[i] / bc2;
                p->w[i] -= lr * mh / (std::sqrt (vh) + eps);
            }
            p->zeroGrad();
        }
    }

    void reset()
    {
        t = 0;
        for (auto* p : ps)
        {
            std::fill (p->m.begin(), p->m.end(), 0.0f);
            std::fill (p->v.begin(), p->v.end(), 0.0f);
            p->zeroGrad();
        }
    }

private:
    std::vector<Param*> ps;
    int64_t t = 0;
};

inline float fastSigmoid (float x) { return 1.0f / (1.0f + std::exp (-x)); }

} // namespace bbwn
