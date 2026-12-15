#pragma once

// Feed-forward compressor in the log domain, for the glue a hot tape gives.
// The gain computer runs every 16 samples on the peak of the 16 before
// (lanes independent or stereo-linked to the larger lane) and the linear gain
// is ramped across the next 16:
//
//   static curve (Giannoulis, Massberg, Reiss, "Digital dynamic range
//   compressor design", JAES 60(6), 2012), threshold T, ratio R, knee W:
//       2 (x - T) < -W     reduction = 0
//       2 |x - T| <= W     reduction = (1 - 1/R) (x - T + W/2)^2 / (2 W)
//       otherwise          reduction = (1 - 1/R) (x - T)
//   fast = one-pole of wanted reduction, attack and release as configured
//   slow = one-pole of fast, attack 150 ms, release 6 x fast release
//   GR   = Max(fast, 0.7 * slow)
//   gain = 10^((makeup - GR) / 20)
//
// The slow follower makes the release programme dependent: after a sustained
// passage the gain recovers on the slow time constant, after a transient on
// the fast one. Default knee 12 dB, the 0.7 weight and the 150 ms slow attack
// are [estimate]s: a wide knee and a low ratio are how tape compresses, and
// the dual release follows the "auto release" of bus compressors.
//
// Promoted from Tape/TapeMachine.h::TapeCompressor.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::dynamics {

class FeedForwardCompressor
{
public:
    static constexpr int kControlInterval = 16;
    static constexpr double kDbPerOctave = 6.020599913279624;
    static constexpr double kMaxMakeupDb = 96.0; // [estimate] bounds gain_ <= ~63096 (prevents Exp2 overflow)

    void Prepare(double fs) noexcept
    {
        const double safeFs = (math::IsFinite(fs) && fs > 0.0) ? math::Clamp(fs, 1.0, 1536000.0) : 48000.0;
        interval_ = static_cast<double>(kControlInterval) / safeFs;
        Configure(thresholdDb_, ratio_, kneeDb_, attackMs_, releaseMs_, makeupConfigDb_, linked_, configEnabled_);
        Reset();
    }

    // Configure explicit static curve, ballistics, and make-up gain.
    // Set enabled = false (or ratio <= 1.0) to ramp cleanly back to unity bypass.
    void Configure(double thresholdDb, double ratio, double kneeDb,
                   double attackMs, double releaseMs, double makeupDb,
                   bool linked, bool enabled = true) noexcept
    {
        const double safeRatio = math::IsFinite(ratio) ? math::Max(ratio, 1.0) : 1.0;
        const double safeMakeup = math::IsFinite(makeupDb)
            ? math::Clamp(makeupDb, -kMaxMakeupDb, kMaxMakeupDb)
            : 0.0;
        const double safeAttack = math::IsFinite(attackMs) ? math::Max(attackMs, 0.05) : 5.0;
        const double safeRelease = math::IsFinite(releaseMs) ? math::Max(releaseMs, 1.0) : 200.0;
        ratio_ = safeRatio;
        attackMs_ = safeAttack;
        releaseMs_ = safeRelease;
        makeupConfigDb_ = safeMakeup;
        configEnabled_ = enabled;
        enabled_ = enabled && (safeRatio > 1.0 || safeMakeup != 0.0);
        linked_ = linked;
        thresholdDb_ = math::IsFinite(thresholdDb) ? thresholdDb : -12.0;
        kneeDb_ = math::IsFinite(kneeDb) ? math::Max(kneeDb, 0.0) : 0.0;
        slope_ = 1.0 / safeRatio - 1.0;
        const math::Double2 eFast = math::Exp(math::Double2::Of(
            -interval_ / (safeAttack * 1.0e-3),
            -interval_ / (safeRelease * 1.0e-3)));
        const math::Double2 eSlow = math::Exp(math::Double2::Of(
            -interval_ / 0.150,
            -interval_ / (6.0 * safeRelease * 1.0e-3)));
        attack_ = eFast[0];
        release_ = eFast[1];
        slowAttack_ = eSlow[0];
        slowRelease_ = eSlow[1];
        makeupTarget_ = enabled ? safeMakeup : 0.0;
        makeupGlide_ = -math::Expm1(-interval_ / 0.025);
        active_ = enabled_ || makeupTarget_ != 0.0 || makeupDb_ != 0.0
               || gain_[0] != 1.0 || gain_[1] != 1.0
               || step_[0] != 0.0 || step_[1] != 0.0;
    }

    void Reset() noexcept
    {
        peak_ = math::Double2::Splat(0.0);
        fast_[0] = fast_[1] = slow_[0] = slow_[1] = 0.0;
        reduction_[0] = reduction_[1] = 0.0;
        makeupTarget_ = math::IsFinite(makeupTarget_)
            ? math::Clamp(makeupTarget_, -kMaxMakeupDb, kMaxMakeupDb)
            : 0.0;
        makeupDb_ = makeupTarget_;
        const double rest = Gain(0.0);
        gain_ = math::Double2::Splat(math::IsFinite(rest) ? rest : 1.0);
        step_ = math::Double2::Splat(0.0);
        rampRemaining_ = 0;
        active_ = enabled_ || makeupDb_ != 0.0 || gain_[0] != 1.0 || gain_[1] != 1.0;
    }

    // Static curve gain reduction in dB (>= 0) at a level in dBFS.
    double Reduction(double levelDb) const noexcept
    {
        if (!math::IsFinite(levelDb))
            return 0.0;
        const double d = levelDb - thresholdDb_;
        const double w = kneeDb_;
        if (w <= 0.0)
            return d > 0.0 ? -slope_ * d : 0.0;
        if (2.0 * d < -w)
            return 0.0;
        if (2.0 * math::Abs(d) <= w)
            return -slope_ * (d + 0.5 * w) * (d + 0.5 * w) / (2.0 * w);
        return -slope_ * d;
    }

    // False once disabled and gain has settled at unity.
    bool Active() const noexcept { return active_; }

    // Largest lane gain reduction at the last control step, dB (>= 0).
    double GainReductionDb() const noexcept { return math::Max(reduction_[0], reduction_[1]); }

    // One control step: peak gathered since the previous step sets the gain
    // ramped over the next kControlInterval samples.
    void Tick() noexcept
    {
        double peak[2] = {
            math::IsFinite(peak_[0]) ? peak_[0] : 0.0,
            math::IsFinite(peak_[1]) ? peak_[1] : 0.0
        };
        peak_ = math::Double2::Splat(0.0);
        if (linked_)
            peak[0] = peak[1] = math::Max(peak[0], peak[1]);
        makeupTarget_ = math::IsFinite(makeupTarget_)
            ? math::Clamp(makeupTarget_, -kMaxMakeupDb, kMaxMakeupDb)
            : 0.0;
        const double nextMakeup = makeupDb_ + makeupGlide_ * (makeupTarget_ - makeupDb_);
        makeupDb_ = math::Abs(makeupTarget_ - nextMakeup) < 1.0e-9 ? makeupTarget_ : nextMakeup;
        if (!math::IsFinite(makeupDb_))
            makeupDb_ = makeupTarget_;
        const math::Double2 pVec = math::Max(math::Double2::Of(peak[0], peak[1]), math::Double2::Splat(1.0e-10));
        const math::Double2 levelDb = kDbPerOctave * math::Log2(pVec);
        for (int lane = 0; lane < 2; ++lane)
        {
            double want = 0.0;
            if (enabled_)
            {
                const double lDb = levelDb[lane];
                const double rawWant = math::IsFinite(lDb) ? Reduction(lDb) : 0.0;
                want = (math::IsFinite(rawWant) && rawWant > 0.0) ? rawWant : 0.0;
            }
            double fast = want + (want > fast_[lane] ? attack_ : release_) * (fast_[lane] - want);
            fast = (math::IsFinite(fast) && fast >= 1.0e-9) ? fast : 0.0;
            double slow = fast + (fast > slow_[lane] ? slowAttack_ : slowRelease_) * (slow_[lane] - fast);
            slow = (math::IsFinite(slow) && slow >= 1.0e-9) ? slow : 0.0;
            double reduction = math::Max(fast, 0.7 * slow);
            if (!enabled_ && reduction < 1.0e-6)
                fast = slow = reduction = 0.0;
            fast_[lane] = fast;
            slow_[lane] = slow;
            reduction_[lane] = reduction;
        }
        const double db0 = math::Clamp(makeupDb_ - reduction_[0], -1000.0, kMaxMakeupDb);
        const double db1 = math::Clamp(makeupDb_ - reduction_[1], -1000.0, kMaxMakeupDb);
        const math::Double2 dbVec = math::Double2::Of(db0, db1);
        const math::Double2 rawAim = (dbVec[0] == 0.0 && dbVec[1] == 0.0)
            ? math::Double2::Splat(1.0)
            : math::Exp2(dbVec * (1.0 / kDbPerOctave));
        const math::Double2 aimVec = math::Double2::Of(
            math::IsFinite(rawAim[0]) ? rawAim[0] : 1.0,
            math::IsFinite(rawAim[1]) ? rawAim[1] : 1.0);
        if (!math::IsFinite(gain_[0]) || !math::IsFinite(gain_[1]))
            gain_ = aimVec;
        const math::Double2 gap = aimVec - gain_;
        if (math::Abs(gap[0]) < 1.0e-12 && math::Abs(gap[1]) < 1.0e-12)
        {
            gain_ = aimVec;
            step_ = math::Double2::Splat(0.0);
            rampRemaining_ = 0;
        }
        else
        {
            step_ = gap * (1.0 / kControlInterval);
            rampRemaining_ = kControlInterval;
        }
        active_ = enabled_ || makeupTarget_ != 0.0 || makeupDb_ != 0.0
               || gain_[0] != 1.0 || gain_[1] != 1.0
               || step_[0] != 0.0 || step_[1] != 0.0;
    }

    void Process(math::Double2* io, int count) noexcept
    {
        if (io == nullptr || count <= 0)
            return;
        const int rampCount = rampRemaining_ < count ? rampRemaining_ : count;
        math::Double2 peak = peak_;
        math::Double2 gain = gain_;
        const math::Double2 step = step_;
        int i = 0;
        for (; i < rampCount; ++i)
        {
            const math::Double2 clean = math::Double2::Of(
                math::IsFinite(io[i][0]) ? io[i][0] : 0.0,
                math::IsFinite(io[i][1]) ? io[i][1] : 0.0);
            peak = math::Max(math::Abs(clean), peak);
            gain += step;
            io[i] = clean * gain;
        }
        if (rampCount > 0)
        {
            rampRemaining_ -= rampCount;
            if (rampRemaining_ == 0)
                step_ = math::Double2::Splat(0.0);
        }
        for (; i < count; ++i)
        {
            const math::Double2 clean = math::Double2::Of(
                math::IsFinite(io[i][0]) ? io[i][0] : 0.0,
                math::IsFinite(io[i][1]) ? io[i][1] : 0.0);
            peak = math::Max(math::Abs(clean), peak);
            io[i] = clean * gain;
        }
        peak_ = peak;
        gain_ = gain;
    }

protected:
    double Gain(double reductionDb) const noexcept
    {
        const double raw = makeupDb_ - reductionDb;
        const double db = math::IsFinite(raw) ? math::Clamp(raw, -1000.0, kMaxMakeupDb) : 0.0;
        return db == 0.0 ? 1.0 : math::Exp2(db / kDbPerOctave);
    }

    double interval_ = 16.0 / 48000.0;
    bool enabled_ = false;
    bool configEnabled_ = false;
    bool linked_ = false;
    bool active_ = false;
    double thresholdDb_ = -12.0;
    double ratio_ = 1.0;
    double kneeDb_ = 12.0;
    double attackMs_ = 5.0;
    double releaseMs_ = 200.0;
    double makeupConfigDb_ = 0.0;
    double slope_ = 0.0; // 1 / ratio - 1
    double attack_ = 0.0, release_ = 0.0, slowAttack_ = 0.0, slowRelease_ = 0.0;
    double makeupDb_ = 0.0;
    double makeupTarget_ = 0.0;
    double makeupGlide_ = 0.0125;
    double fast_[2] = { 0.0, 0.0 };
    double slow_[2] = { 0.0, 0.0 };
    double reduction_[2] = { 0.0, 0.0 };
    int rampRemaining_ = 0;
    math::Double2 peak_ = math::Double2::Splat(0.0);
    math::Double2 gain_ = math::Double2::Splat(1.0);
    math::Double2 step_ = math::Double2::Splat(0.0);
};

} // namespace protocodus::dsp::dynamics
