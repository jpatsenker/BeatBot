// Metal GPU training backend. Batched transcription of the CPU backprop in
// Layers.h / WaveNetAutoencoder.h: every kernel is a direct port of the
// corresponding CPU loop with an added batch dimension, weights and Adam
// state stay resident on the GPU for the whole stage, and one command
// buffer per minibatch runs forward, backward and the optimizer step.
//
// Correctness story: createMetalBackend() self-tests against CpuBackend on
// an identical tiny batch before it is ever used (see MetalBackend.h).

#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "MetalBackend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <utility>

namespace bbwn
{

// Buffer index layout of each kernel matches the dispatch helpers below:
// device buffers first (0..N-1), then one constant argument struct at N.
//
// NB: this source is compiled by the Metal Shading Language compiler at
// runtime, and MSL reserves words that plain C++ does not: `kernel`,
// `vertex`, `fragment`, `device`, `constant`, `thread`, `threadgroup`,
// `sampler`, `texture`, `half`, `uchar`, `ushort`, ... Never use them as
// identifiers here — C++-side validation will NOT catch it (that is
// exactly how a field once named `kernel` broke the GPU path on-device
// while passing every Linux test).
static const char* kKernelSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ConvDims  { uint B, inCh, outCh, len, ksize, dilation; };
struct DenseDims { uint B, inSize, outSize; };
struct UIntArg   { uint n; };
struct MseDims   { uint B, perItem; };
struct AdamArgs  { uint n; float lr, b1c, b2c, gradScale; };

inline float sigm (float x) { return 1.0f / (1.0f + exp (-x)); }

// y[b][o][t] = bias[o] + sum_i sum_k w[o][i][k] * x[b][i][t-(K-1-k)*dil]
kernel void conv_fwd (device const float* x    [[buffer(0)]],
                      device const float* w    [[buffer(1)]],
                      device const float* bias [[buffer(2)]],
                      device float* y          [[buffer(3)]],
                      constant ConvDims& d     [[buffer(4)]],
                      uint tid [[thread_position_in_grid]])
{
    const uint total = d.B * d.outCh * d.len;
    if (tid >= total) return;
    const uint t = tid % d.len;
    const uint o = (tid / d.len) % d.outCh;
    const uint b = tid / (d.len * d.outCh);
    float acc = bias[o];
    for (uint i = 0; i < d.inCh; ++i)
    {
        device const float* xr = x + ((b * d.inCh + i) * d.len);
        device const float* wr = w + ((o * d.inCh + i) * d.ksize);
        for (uint k = 0; k < d.ksize; ++k)
        {
            const int src = (int) t - (int) ((d.ksize - 1u - k) * d.dilation);
            if (src >= 0)
                acc += wr[k] * xr[src];
        }
    }
    y[tid] = acc;
}

// dw[o][i][k] = sum_b sum_t dy[b][o][t] * x[b][i][t-(K-1-k)*dil]
kernel void conv_bwd_dw (device const float* x  [[buffer(0)]],
                         device const float* dy [[buffer(1)]],
                         device float* gw       [[buffer(2)]],
                         constant ConvDims& d   [[buffer(3)]],
                         uint tid [[thread_position_in_grid]])
{
    const uint total = d.outCh * d.inCh * d.ksize;
    if (tid >= total) return;
    const uint k = tid % d.ksize;
    const uint i = (tid / d.ksize) % d.inCh;
    const uint o = tid / (d.ksize * d.inCh);
    const uint shift = (d.ksize - 1u - k) * d.dilation;
    float acc = 0.0f;
    for (uint b = 0; b < d.B; ++b)
    {
        device const float* xr  = x  + ((b * d.inCh  + i) * d.len);
        device const float* dyr = dy + ((b * d.outCh + o) * d.len);
        for (uint t = shift; t < d.len; ++t)
            acc += dyr[t] * xr[t - shift];
    }
    gw[tid] = acc;
}

kernel void conv_bwd_db (device const float* dy [[buffer(0)]],
                         device float* gb       [[buffer(1)]],
                         constant ConvDims& d   [[buffer(2)]],
                         uint tid [[thread_position_in_grid]])
{
    if (tid >= d.outCh) return;
    float acc = 0.0f;
    for (uint b = 0; b < d.B; ++b)
    {
        device const float* dyr = dy + ((b * d.outCh + tid) * d.len);
        for (uint t = 0; t < d.len; ++t)
            acc += dyr[t];
    }
    gb[tid] = acc;
}

// dx[b][i][s] = sum_o sum_k w[o][i][k] * dy[b][o][s+(K-1-k)*dil]
kernel void conv_bwd_dx (device const float* dy [[buffer(0)]],
                         device const float* w  [[buffer(1)]],
                         device float* dx       [[buffer(2)]],
                         constant ConvDims& d   [[buffer(3)]],
                         uint tid [[thread_position_in_grid]])
{
    const uint total = d.B * d.inCh * d.len;
    if (tid >= total) return;
    const uint s = tid % d.len;
    const uint i = (tid / d.len) % d.inCh;
    const uint b = tid / (d.len * d.inCh);
    float acc = 0.0f;
    for (uint o = 0; o < d.outCh; ++o)
    {
        device const float* dyr = dy + ((b * d.outCh + o) * d.len);
        device const float* wr  = w  + ((o * d.inCh  + i) * d.ksize);
        for (uint k = 0; k < d.ksize; ++k)
        {
            const uint t = s + (d.ksize - 1u - k) * d.dilation;
            if (t < d.len)
                acc += wr[k] * dyr[t];
        }
    }
    dx[tid] = acc;
}

kernel void dense_fwd (device const float* x    [[buffer(0)]],
                       device const float* w    [[buffer(1)]],
                       device const float* bias [[buffer(2)]],
                       device float* y          [[buffer(3)]],
                       constant DenseDims& d    [[buffer(4)]],
                       uint tid [[thread_position_in_grid]])
{
    const uint total = d.B * d.outSize;
    if (tid >= total) return;
    const uint j = tid % d.outSize;
    const uint b = tid / d.outSize;
    device const float* xr = x + (b * d.inSize);
    device const float* wr = w + (j * d.inSize);
    float acc = bias[j];
    for (uint i = 0; i < d.inSize; ++i)
        acc += wr[i] * xr[i];
    y[tid] = acc;
}

kernel void dense_bwd_dw (device const float* x  [[buffer(0)]],
                          device const float* dy [[buffer(1)]],
                          device float* gw       [[buffer(2)]],
                          constant DenseDims& d  [[buffer(3)]],
                          uint tid [[thread_position_in_grid]])
{
    const uint total = d.outSize * d.inSize;
    if (tid >= total) return;
    const uint i = tid % d.inSize;
    const uint j = tid / d.inSize;
    float acc = 0.0f;
    for (uint b = 0; b < d.B; ++b)
        acc += dy[b * d.outSize + j] * x[b * d.inSize + i];
    gw[tid] = acc;
}

kernel void dense_bwd_db (device const float* dy [[buffer(0)]],
                          device float* gb       [[buffer(1)]],
                          constant DenseDims& d  [[buffer(2)]],
                          uint tid [[thread_position_in_grid]])
{
    if (tid >= d.outSize) return;
    float acc = 0.0f;
    for (uint b = 0; b < d.B; ++b)
        acc += dy[b * d.outSize + tid];
    gb[tid] = acc;
}

kernel void dense_bwd_dx (device const float* dy [[buffer(0)]],
                          device const float* w  [[buffer(1)]],
                          device float* dx       [[buffer(2)]],
                          constant DenseDims& d  [[buffer(3)]],
                          uint tid [[thread_position_in_grid]])
{
    const uint total = d.B * d.inSize;
    if (tid >= total) return;
    const uint i = tid % d.inSize;
    const uint b = tid / d.inSize;
    float acc = 0.0f;
    for (uint j = 0; j < d.outSize; ++j)
        acc += w[j * d.inSize + i] * dy[b * d.outSize + j];
    dx[tid] = acc;
}

kernel void gate_fwd (device const float* f [[buffer(0)]],
                      device const float* g [[buffer(1)]],
                      device float* h       [[buffer(2)]],
                      constant UIntArg& a   [[buffer(3)]],
                      uint tid [[thread_position_in_grid]])
{
    if (tid >= a.n) return;
    h[tid] = tanh (f[tid]) * sigm (g[tid]);
}

kernel void gate_bwd (device const float* f  [[buffer(0)]],
                      device const float* g  [[buffer(1)]],
                      device const float* dh [[buffer(2)]],
                      device float* df       [[buffer(3)]],
                      device float* dg       [[buffer(4)]],
                      constant UIntArg& a    [[buffer(5)]],
                      uint tid [[thread_position_in_grid]])
{
    if (tid >= a.n) return;
    const float th = tanh (f[tid]);
    const float sg = sigm (g[tid]);
    df[tid] = dh[tid] * sg * (1.0f - th * th);
    dg[tid] = dh[tid] * th * sg * (1.0f - sg);
}

kernel void add2 (device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device float* out     [[buffer(2)]],
                  constant UIntArg& n   [[buffer(3)]],
                  uint tid [[thread_position_in_grid]])
{
    if (tid >= n.n) return;
    out[tid] = a[tid] + b[tid];
}

kernel void add3 (device const float* a [[buffer(0)]],
                  device const float* b [[buffer(1)]],
                  device const float* c [[buffer(2)]],
                  device float* out     [[buffer(3)]],
                  constant UIntArg& n   [[buffer(4)]],
                  uint tid [[thread_position_in_grid]])
{
    if (tid >= n.n) return;
    out[tid] = a[tid] + b[tid] + c[tid];
}

kernel void tanh_ip (device float* y     [[buffer(0)]],
                     constant UIntArg& n [[buffer(1)]],
                     uint tid [[thread_position_in_grid]])
{
    if (tid >= n.n) return;
    y[tid] = tanh (y[tid]);
}

// dz *= (1 - z^2), where z is the tanh *output*
kernel void tanh_bwd_ip (device const float* z [[buffer(0)]],
                         device float* dz      [[buffer(1)]],
                         constant UIntArg& n   [[buffer(2)]],
                         uint tid [[thread_position_in_grid]])
{
    if (tid >= n.n) return;
    dz[tid] *= (1.0f - z[tid] * z[tid]);
}

// per-batch-item MSE and its gradient: loss[b] = mean_j (y-x)^2,
// dy = 2 (y-x) / perItem   (matches WaveNetAutoencoder::accumulateGradients)
kernel void mse_grad (device const float* y [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device float* dy      [[buffer(2)]],
                      device float* loss    [[buffer(3)]],
                      constant MseDims& d   [[buffer(4)]],
                      uint tid [[thread_position_in_grid]])
{
    if (tid >= d.B) return;
    const uint base = tid * d.perItem;
    const float invN = 1.0f / (float) d.perItem;
    float acc = 0.0f;
    for (uint j = 0; j < d.perItem; ++j)
    {
        const float e = y[base + j] - x[base + j];
        acc += e * e;
        dy[base + j] = 2.0f * e * invN;
    }
    loss[tid] = acc * invN;
}

kernel void adam_step (device float* w      [[buffer(0)]],
                       device float* g      [[buffer(1)]],
                       device float* m      [[buffer(2)]],
                       device float* v      [[buffer(3)]],
                       constant AdamArgs& a [[buffer(4)]],
                       uint tid [[thread_position_in_grid]])
{
    if (tid >= a.n) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float grad = g[tid] * a.gradScale;
    m[tid] = b1 * m[tid] + (1.0f - b1) * grad;
    v[tid] = b2 * v[tid] + (1.0f - b2) * grad * grad;
    const float mh = m[tid] / a.b1c;
    const float vh = v[tid] / a.b2c;
    w[tid] -= a.lr * mh / (sqrt (vh) + eps);
    g[tid] = 0.0f;
}
)MSL";

// argument structs mirrored on the host (plain uint32/float: no padding)
struct ConvDims  { uint32_t B, inCh, outCh, len, kernel, dilation; };
struct DenseDims { uint32_t B, inSize, outSize; };
struct UIntArg   { uint32_t n; };
struct MseDims   { uint32_t B, perItem; };
struct AdamArgs  { uint32_t n; float lr, b1c, b2c, gradScale; };

class MetalBackend : public TrainBackend
{
public:
    bool initDevice (std::string& err)
    {
        device = MTLCreateSystemDefaultDevice();
        if (device == nil) { err = "no Metal device available"; return false; }
        backendName = std::string ("Metal GPU (") + device.name.UTF8String + ")";
        queue = [device newCommandQueue];

        NSError* nsErr = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource: @(kKernelSource)
                                                  options: [MTLCompileOptions new]
                                                    error: &nsErr];
        if (lib == nil)
        {
            err = std::string ("Metal kernel compile failed: ")
                + (nsErr != nil ? nsErr.localizedDescription.UTF8String : "unknown");
            return false;
        }
        for (NSString* fn in lib.functionNames)
        {
            id<MTLFunction> f = [lib newFunctionWithName: fn];
            id<MTLComputePipelineState> ps =
                [device newComputePipelineStateWithFunction: f error: &nsErr];
            if (ps == nil)
            {
                err = std::string ("Metal pipeline failed for ") + fn.UTF8String;
                return false;
            }
            pipes[fn.UTF8String] = ps;
        }
        return true;
    }

    // Train one tiny identical batch on CPU and GPU and compare the
    // resulting weights. Catches any kernel/transcription bug up front.
    bool selfTest (std::string& err)
    {
        AEConfig ac;
        ac.inCh = 1; ac.width = 16; ac.channels = 4; ac.blocks = 2; ac.latentDim = 3;
        std::mt19937 r1 (42), r2 (42);
        WaveNetAutoencoder cpuNet, gpuNet;
        cpuNet.init (ac, r1);
        gpuNet.init (ac, r2);

        std::vector<Tensor> ds;
        std::mt19937 xr (9);
        std::normal_distribution<float> nd (0.0f, 0.5f);
        for (int i = 0; i < 4; ++i)
        {
            Tensor t (1, 16);
            for (auto& v : t.d) v = nd (xr);
            ds.push_back (std::move (t));
        }
        const size_t idx[4] = { 0, 1, 2, 3 };

        CpuBackend cpu;
        cpu.prepareStage (cpuNet, 4);
        const float lossCpu = cpu.trainBatch (cpuNet, ds, idx, 4, 1e-3f);

        if (! prepareStage (gpuNet, 4))
            { err = "Metal prepareStage failed"; return false; }
        const float lossGpu = trainBatch (gpuNet, ds, idx, 4, 1e-3f);
        finishStage (gpuNet);

        if (! (std::abs (lossGpu - lossCpu) <= 1e-3f * std::max (1.0f, std::abs (lossCpu))))
        {
            err = "Metal self-test: loss mismatch (cpu " + std::to_string (lossCpu)
                + " vs gpu " + std::to_string (lossGpu) + ")";
            return false;
        }

        const auto pa = cpuNet.params();
        const auto pb = gpuNet.params();
        float worst = 0.0f;
        for (size_t p = 0; p < pa.size(); ++p)
            for (size_t i = 0; i < pa[p]->w.size(); ++i)
                worst = std::max (worst, std::abs (pa[p]->w[i] - pb[p]->w[i]));
        if (worst > 1e-3f)
        {
            err = "Metal self-test: weight divergence " + std::to_string (worst);
            return false;
        }
        return true;
    }

    // ---- TrainBackend -----------------------------------------------------
    bool prepareStage (WaveNetAutoencoder& net, int maxBatch) override
    {
      @autoreleasepool
      {
        cfg = net.config();
        Bmax = (uint32_t) std::max (1, maxBatch);
        adamT = 0;
        allParams.clear();
        paramStore.clear();

        const auto actBytes  = (size_t) Bmax * cfg.channels * cfg.width * sizeof (float);
        const auto ioBytes   = (size_t) Bmax * cfg.inCh * cfg.width * sizeof (float);
        const auto latBytes  = (size_t) Bmax * cfg.latentDim * sizeof (float);

        xBuf  = makeBuf (ioBytes);
        yBuf  = makeBuf (ioBytes);
        dyBuf = makeBuf (ioBytes);
        zBuf  = makeBuf (latBytes);
        dzBuf = makeBuf (latBytes);
        lossBuf = makeBuf ((size_t) Bmax * sizeof (float));

        auto actVec = [&] (std::vector<id<MTLBuffer>>& v, int n)
        {
            v.assign ((size_t) n, nil);
            for (auto& b : v) b = makeBuf (actBytes);
        };
        actVec (encAct, cfg.blocks + 1);
        actVec (decAct, cfg.blocks + 1);
        actVec (encF, cfg.blocks); actVec (encG, cfg.blocks); actVec (encH, cfg.blocks);
        actVec (decF, cfg.blocks); actVec (decG, cfg.blocks); actVec (decH, cfg.blocks);
        rTmp = makeBuf (actBytes); dhTmp = makeBuf (actBytes);
        dfTmp = makeBuf (actBytes); dgTmp = makeBuf (actBytes);
        t1 = makeBuf (actBytes); t2 = makeBuf (actBytes);
        dA = makeBuf (actBytes); dB = makeBuf (actBytes);

        gEncIn = makeConv (net.encIn);
        gDecOut = makeConv (net.decOut);
        gEncBlocks.clear(); gDecBlocks.clear();
        for (int b = 0; b < cfg.blocks; ++b)
        {
            gEncBlocks.push_back ({ makeConv (net.encBlocks[(size_t) b].convF),
                                    makeConv (net.encBlocks[(size_t) b].convG),
                                    makeConv (net.encBlocks[(size_t) b].conv1) });
            gDecBlocks.push_back ({ makeConv (net.decBlocks[(size_t) b].convF),
                                    makeConv (net.decBlocks[(size_t) b].convG),
                                    makeConv (net.decBlocks[(size_t) b].conv1) });
        }
        gEncDense = makeDense (net.encDense);
        gDecDense = makeDense (net.decDense);
        return xBuf != nil;
      }
    }

    float trainBatch (WaveNetAutoencoder&, const std::vector<Tensor>& dataset,
                      const size_t* indices, int count, float lr) override
    {
      @autoreleasepool
      {
        const auto B = (uint32_t) count;
        const uint32_t W = (uint32_t) cfg.width, C = (uint32_t) cfg.channels;
        const uint32_t D = (uint32_t) cfg.latentDim;
        const uint32_t actN = B * C * W;
        const size_t winFloats = (size_t) cfg.inCh * cfg.width;

        auto* xp = (float*) xBuf.contents;
        for (int i = 0; i < count; ++i)
            std::memcpy (xp + (size_t) i * winFloats,
                         dataset[indices[i]].d.data(), winFloats * sizeof (float));

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // ---- forward: encoder ----
        convFwd (enc, gEncIn, xBuf, encAct[0], B);
        for (int b = 0; b < cfg.blocks; ++b)
        {
            convFwd (enc, gEncBlocks[(size_t) b].f, encAct[(size_t) b], encF[(size_t) b], B);
            convFwd (enc, gEncBlocks[(size_t) b].g, encAct[(size_t) b], encG[(size_t) b], B);
            elem (enc, "gate_fwd", actN, { encF[(size_t) b], encG[(size_t) b], encH[(size_t) b] });
            convFwd (enc, gEncBlocks[(size_t) b].one, encH[(size_t) b], rTmp, B);
            elem (enc, "add2", actN, { encAct[(size_t) b], rTmp, encAct[(size_t) b + 1] });
        }
        denseFwd (enc, gEncDense, encAct[(size_t) cfg.blocks], zBuf, B);
        elem (enc, "tanh_ip", B * D, { zBuf });

        // ---- forward: decoder ----
        denseFwd (enc, gDecDense, zBuf, decAct[0], B);
        for (int b = 0; b < cfg.blocks; ++b)
        {
            convFwd (enc, gDecBlocks[(size_t) b].f, decAct[(size_t) b], decF[(size_t) b], B);
            convFwd (enc, gDecBlocks[(size_t) b].g, decAct[(size_t) b], decG[(size_t) b], B);
            elem (enc, "gate_fwd", actN, { decF[(size_t) b], decG[(size_t) b], decH[(size_t) b] });
            convFwd (enc, gDecBlocks[(size_t) b].one, decH[(size_t) b], rTmp, B);
            elem (enc, "add2", actN, { decAct[(size_t) b], rTmp, decAct[(size_t) b + 1] });
        }
        convFwd (enc, gDecOut, decAct[(size_t) cfg.blocks], yBuf, B);

        // ---- loss ----
        {
            MseDims d { B, (uint32_t) winFloats };
            dispatch (enc, "mse_grad", B, { yBuf, xBuf, dyBuf, lossBuf }, &d, sizeof (d));
        }

        // ---- backward: decoder ----
        convBwd (enc, gDecOut, decAct[(size_t) cfg.blocks], dyBuf, dA, B);
        for (int b = cfg.blocks - 1; b >= 0; --b)
        {
            convBwd (enc, gDecBlocks[(size_t) b].one, decH[(size_t) b], dA, dhTmp, B);
            elem (enc, "gate_bwd", actN,
                  { decF[(size_t) b], decG[(size_t) b], dhTmp, dfTmp, dgTmp });
            convBwd (enc, gDecBlocks[(size_t) b].f, decAct[(size_t) b], dfTmp, t1, B);
            convBwd (enc, gDecBlocks[(size_t) b].g, decAct[(size_t) b], dgTmp, t2, B);
            elem (enc, "add3", actN, { dA, t1, t2, dB });
            std::swap (dA, dB);
        }
        denseBwd (enc, gDecDense, zBuf, dA, dzBuf, B);

        // ---- backward: latent tanh, then encoder ----
        elem (enc, "tanh_bwd_ip", B * D, { zBuf, dzBuf });
        denseBwd (enc, gEncDense, encAct[(size_t) cfg.blocks], dzBuf, dA, B);
        for (int b = cfg.blocks - 1; b >= 0; --b)
        {
            convBwd (enc, gEncBlocks[(size_t) b].one, encH[(size_t) b], dA, dhTmp, B);
            elem (enc, "gate_bwd", actN,
                  { encF[(size_t) b], encG[(size_t) b], dhTmp, dfTmp, dgTmp });
            convBwd (enc, gEncBlocks[(size_t) b].f, encAct[(size_t) b], dfTmp, t1, B);
            convBwd (enc, gEncBlocks[(size_t) b].g, encAct[(size_t) b], dgTmp, t2, B);
            elem (enc, "add3", actN, { dA, t1, t2, dB });
            std::swap (dA, dB);
        }
        convBwd (enc, gEncIn, xBuf, dA, nil, B);   // dx at the input is unused

        // ---- optimizer ----
        ++adamT;
        const float b1c = 1.0f - std::pow (0.9f, (float) adamT);
        const float b2c = 1.0f - std::pow (0.999f, (float) adamT);
        for (auto* p : allParams)
        {
            AdamArgs a { p->n, lr, b1c, b2c, 1.0f / (float) B };
            dispatch (enc, "adam_step", p->n, { p->w, p->g, p->m, p->v }, &a, sizeof (a));
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error != nil)
        {
            const std::string msg = std::string ("Metal command buffer error: ")
                                  + cb.error.localizedDescription.UTF8String;
            std::fprintf (stderr, "bbwn: %s\n", msg.c_str());
            log (msg);
            return std::numeric_limits<float>::quiet_NaN();
        }

        const auto* lp = (const float*) lossBuf.contents;
        float sum = 0.0f;
        for (uint32_t i = 0; i < B; ++i)
            sum += lp[i];
        return sum / (float) B;
      }
    }

    void finishStage (WaveNetAutoencoder&) override
    {
        for (auto* p : allParams)
            std::memcpy (p->cpu->w.data(), p->w.contents, p->cpu->w.size() * sizeof (float));
    }

    const char* name() const override { return backendName.c_str(); }

private:
    struct GpuParam
    {
        id<MTLBuffer> w = nil, g = nil, m = nil, v = nil;
        uint32_t n = 0;
        Param* cpu = nullptr;
    };
    struct GpuConv  { GpuParam wgt, bias; uint32_t inCh = 0, outCh = 0, kernel = 1, dilation = 1; };
    struct GpuDense { GpuParam wgt, bias; uint32_t inSize = 0, outSize = 0; };
    struct GpuBlock { GpuConv f, g, one; };

    id<MTLBuffer> makeBuf (size_t bytes)
    {
        id<MTLBuffer> b = [device newBufferWithLength: bytes
                                              options: MTLResourceStorageModeShared];
        if (b != nil)
            std::memset (b.contents, 0, bytes);
        return b;
    }

    GpuParam makeParam (Param& p)
    {
        GpuParam gp;
        gp.n = (uint32_t) p.w.size();
        gp.cpu = &p;
        gp.w = [device newBufferWithBytes: p.w.data()
                                   length: p.w.size() * sizeof (float)
                                  options: MTLResourceStorageModeShared];
        gp.g = makeBuf (p.w.size() * sizeof (float));
        gp.m = makeBuf (p.w.size() * sizeof (float));
        gp.v = makeBuf (p.w.size() * sizeof (float));
        allParams.push_back (&paramStore.emplace_back (gp));
        return gp;
    }

    GpuConv makeConv (Conv1d& c)
    {
        GpuConv gc;
        gc.inCh = (uint32_t) c.inCh; gc.outCh = (uint32_t) c.outCh;
        gc.kernel = (uint32_t) c.kernel; gc.dilation = (uint32_t) c.dilation;
        gc.wgt = makeParam (c.weight);
        gc.bias = makeParam (c.bias);
        return gc;
    }

    GpuDense makeDense (Dense& d)
    {
        GpuDense gd;
        gd.inSize = (uint32_t) d.inSize; gd.outSize = (uint32_t) d.outSize;
        gd.wgt = makeParam (d.weight);
        gd.bias = makeParam (d.bias);
        return gd;
    }

    void dispatch (id<MTLComputeCommandEncoder> enc, const char* kernel, uint32_t total,
                   std::initializer_list<id<MTLBuffer>> bufs,
                   const void* args, size_t argsSize)
    {
        id<MTLComputePipelineState> ps = pipes[kernel];
        [enc setComputePipelineState: ps];
        NSUInteger i = 0;
        for (id<MTLBuffer> b : bufs)
            [enc setBuffer: b offset: 0 atIndex: i++];
        [enc setBytes: args length: argsSize atIndex: i];
        const NSUInteger tg = std::min<NSUInteger> (256, ps.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreadgroups: MTLSizeMake ((total + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup: MTLSizeMake (tg, 1, 1)];
    }

    void elem (id<MTLComputeCommandEncoder> enc, const char* kernel, uint32_t n,
               std::initializer_list<id<MTLBuffer>> bufs)
    {
        UIntArg a { n };
        dispatch (enc, kernel, n, bufs, &a, sizeof (a));
    }

    void convFwd (id<MTLComputeCommandEncoder> enc, const GpuConv& c,
                  id<MTLBuffer> x, id<MTLBuffer> y, uint32_t B)
    {
        ConvDims d { B, c.inCh, c.outCh, (uint32_t) cfg.width, c.kernel, c.dilation };
        dispatch (enc, "conv_fwd", B * c.outCh * d.len, { x, c.wgt.w, c.bias.w, y }, &d, sizeof (d));
    }

    void convBwd (id<MTLComputeCommandEncoder> enc, const GpuConv& c,
                  id<MTLBuffer> fwdInput, id<MTLBuffer> dy, id<MTLBuffer> dx, uint32_t B)
    {
        ConvDims d { B, c.inCh, c.outCh, (uint32_t) cfg.width, c.kernel, c.dilation };
        dispatch (enc, "conv_bwd_dw", c.outCh * c.inCh * c.kernel,
                  { fwdInput, dy, c.wgt.g }, &d, sizeof (d));
        dispatch (enc, "conv_bwd_db", c.outCh, { dy, c.bias.g }, &d, sizeof (d));
        if (dx != nil)
            dispatch (enc, "conv_bwd_dx", B * c.inCh * d.len, { dy, c.wgt.w, dx }, &d, sizeof (d));
    }

    void denseFwd (id<MTLComputeCommandEncoder> enc, const GpuDense& dn,
                   id<MTLBuffer> x, id<MTLBuffer> y, uint32_t B)
    {
        DenseDims d { B, dn.inSize, dn.outSize };
        dispatch (enc, "dense_fwd", B * dn.outSize, { x, dn.wgt.w, dn.bias.w, y }, &d, sizeof (d));
    }

    void denseBwd (id<MTLComputeCommandEncoder> enc, const GpuDense& dn,
                   id<MTLBuffer> fwdInput, id<MTLBuffer> dy, id<MTLBuffer> dx, uint32_t B)
    {
        DenseDims d { B, dn.inSize, dn.outSize };
        dispatch (enc, "dense_bwd_dw", dn.outSize * dn.inSize,
                  { fwdInput, dy, dn.wgt.g }, &d, sizeof (d));
        dispatch (enc, "dense_bwd_db", dn.outSize, { dy, dn.bias.g }, &d, sizeof (d));
        dispatch (enc, "dense_bwd_dx", B * dn.inSize, { dy, dn.wgt.w, dx }, &d, sizeof (d));
    }

    // ---- state ---------------------------------------------------------
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    std::string backendName = "Metal GPU";

    AEConfig cfg;
    uint32_t Bmax = 0;
    int64_t adamT = 0;

    std::deque<GpuParam> paramStore;        // stable addresses for allParams
    std::vector<GpuParam*> allParams;
    GpuConv gEncIn, gDecOut;
    std::vector<GpuBlock> gEncBlocks, gDecBlocks;
    GpuDense gEncDense, gDecDense;

    id<MTLBuffer> xBuf = nil, yBuf = nil, dyBuf = nil, zBuf = nil, dzBuf = nil, lossBuf = nil;
    std::vector<id<MTLBuffer>> encAct, decAct, encF, encG, encH, decF, decG, decH;
    id<MTLBuffer> rTmp = nil, dhTmp = nil, dfTmp = nil, dgTmp = nil,
                  t1 = nil, t2 = nil, dA = nil, dB = nil;
};

std::unique_ptr<TrainBackend> createMetalBackend (std::string& errorOut)
{
    @autoreleasepool
    {
        auto backend = std::make_unique<MetalBackend>();
        if (! backend->initDevice (errorOut))
            return nullptr;
        if (! backend->selfTest (errorOut))
            return nullptr;
        return backend;
    }
}

} // namespace bbwn

#endif // __APPLE__
