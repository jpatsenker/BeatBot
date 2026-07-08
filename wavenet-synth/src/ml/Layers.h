// Trainable layers: causal dilated Conv1d, Dense, and the gated residual
// WaveNet block. Each layer caches what it needs in forward() so that
// backward() can compute gradients (accumulated into Param::g) and the
// gradient w.r.t. its input.
#pragma once

#include "Tensor.h"

namespace bbwn
{

// Causal dilated 1-D convolution. Output length == input length; the
// receptive field only looks backwards in time (zero padding on the left),
// which is the defining property of WaveNet's convolutions.
class Conv1d
{
public:
    void init (int inCh_, int outCh_, int kernel_, int dilation_, std::mt19937& rng)
    {
        inCh = inCh_; outCh = outCh_; kernel = kernel_; dilation = dilation_;
        const float scale = std::sqrt (2.0f / (float) (inCh * kernel));
        weight.init ((size_t) outCh * inCh * kernel, scale, rng);
        bias.initZero ((size_t) outCh);
    }

    void forward (const Tensor& x, Tensor& y)
    {
        lastIn = x;
        y.resize (outCh, x.len);
        for (int o = 0; o < outCh; ++o)
        {
            const float b = bias.w[(size_t) o];
            for (int t = 0; t < x.len; ++t)
            {
                float acc = b;
                for (int i = 0; i < inCh; ++i)
                {
                    const float* wr = &weight.w[wIdx (o, i, 0)];
                    for (int k = 0; k < kernel; ++k)
                    {
                        const int src = t - (kernel - 1 - k) * dilation;
                        if (src >= 0)
                            acc += wr[k] * x.at (i, src);
                    }
                }
                y.at (o, t) = acc;
            }
        }
    }

    // dy: gradient w.r.t. output. Accumulates weight/bias grads and writes dx.
    void backward (const Tensor& dy, Tensor& dx)
    {
        dx.resize (inCh, lastIn.len);
        for (int o = 0; o < outCh; ++o)
        {
            float dbAcc = 0.0f;
            for (int t = 0; t < dy.len; ++t)
            {
                const float go = dy.at (o, t);
                dbAcc += go;
                for (int i = 0; i < inCh; ++i)
                {
                    float* gw = &weight.g[wIdx (o, i, 0)];
                    const float* wr = &weight.w[wIdx (o, i, 0)];
                    for (int k = 0; k < kernel; ++k)
                    {
                        const int src = t - (kernel - 1 - k) * dilation;
                        if (src >= 0)
                        {
                            gw[k] += go * lastIn.at (i, src);
                            dx.at (i, src) += wr[k] * go;
                        }
                    }
                }
            }
            bias.g[(size_t) o] += dbAcc;
        }
    }

    void collectParams (std::vector<Param*>& out) { out.push_back (&weight); out.push_back (&bias); }

    Param weight, bias;
    int inCh = 0, outCh = 0, kernel = 1, dilation = 1;

private:
    size_t wIdx (int o, int i, int k) const
    {
        return ((size_t) o * inCh + (size_t) i) * (size_t) kernel + (size_t) k;
    }

    Tensor lastIn;
};

// Fully connected layer over a flattened tensor.
class Dense
{
public:
    void init (int inSize_, int outSize_, std::mt19937& rng)
    {
        inSize = inSize_; outSize = outSize_;
        weight.init ((size_t) outSize * inSize, std::sqrt (1.0f / (float) inSize), rng);
        bias.initZero ((size_t) outSize);
    }

    void forward (const std::vector<float>& x, std::vector<float>& y)
    {
        lastIn = x;
        y.assign ((size_t) outSize, 0.0f);
        for (int j = 0; j < outSize; ++j)
        {
            const float* wr = &weight.w[(size_t) j * inSize];
            float acc = bias.w[(size_t) j];
            for (int i = 0; i < inSize; ++i)
                acc += wr[i] * x[(size_t) i];
            y[(size_t) j] = acc;
        }
    }

    void backward (const std::vector<float>& dy, std::vector<float>& dx)
    {
        dx.assign ((size_t) inSize, 0.0f);
        for (int j = 0; j < outSize; ++j)
        {
            const float gj = dy[(size_t) j];
            bias.g[(size_t) j] += gj;
            float* gw = &weight.g[(size_t) j * inSize];
            const float* wr = &weight.w[(size_t) j * inSize];
            for (int i = 0; i < inSize; ++i)
            {
                gw[i] += gj * lastIn[(size_t) i];
                dx[(size_t) i] += wr[i] * gj;
            }
        }
    }

    void collectParams (std::vector<Param*>& out) { out.push_back (&weight); out.push_back (&bias); }

    Param weight, bias;
    int inSize = 0, outSize = 0;

private:
    std::vector<float> lastIn;
};

// Gated residual WaveNet block:
//   f = convF(x); g = convG(x); h = tanh(f) * sigmoid(g); y = x + conv1x1(h)
class GatedResBlock
{
public:
    void init (int channels, int dilation, std::mt19937& rng)
    {
        convF.init (channels, channels, 2, dilation, rng);
        convG.init (channels, channels, 2, dilation, rng);
        conv1.init (channels, channels, 1, 1, rng);
    }

    void forward (const Tensor& x, Tensor& y)
    {
        convF.forward (x, f);
        convG.forward (x, g);
        h.resize (f.ch, f.len);
        for (size_t i = 0; i < h.d.size(); ++i)
            h.d[i] = std::tanh (f.d[i]) * fastSigmoid (g.d[i]);

        Tensor r;
        conv1.forward (h, r);
        y.resize (x.ch, x.len);
        for (size_t i = 0; i < y.d.size(); ++i)
            y.d[i] = x.d[i] + r.d[i];
    }

    void backward (const Tensor& dy, Tensor& dx)
    {
        Tensor dh;
        conv1.backward (dy, dh);

        Tensor df (f.ch, f.len), dg (g.ch, g.len);
        for (size_t i = 0; i < dh.d.size(); ++i)
        {
            const float th = std::tanh (f.d[i]);
            const float sg = fastSigmoid (g.d[i]);
            df.d[i] = dh.d[i] * sg * (1.0f - th * th);
            dg.d[i] = dh.d[i] * th * sg * (1.0f - sg);
        }

        Tensor dx1, dx2;
        convF.backward (df, dx1);
        convG.backward (dg, dx2);

        dx.resize (dy.ch, dy.len);
        for (size_t i = 0; i < dx.d.size(); ++i)
            dx.d[i] = dy.d[i] + dx1.d[i] + dx2.d[i];   // residual path + both conv paths
    }

    void collectParams (std::vector<Param*>& out)
    {
        convF.collectParams (out);
        convG.collectParams (out);
        conv1.collectParams (out);
    }

    Conv1d convF, convG, conv1;

private:
    Tensor f, g, h;
};

} // namespace bbwn
