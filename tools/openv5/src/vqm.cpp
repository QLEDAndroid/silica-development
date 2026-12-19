#include "openv5/vqm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "openv5/epr.hpp"
#include "openv5/fft.hpp"
#include "openv5/util.hpp"

namespace openv5 {

namespace {

constexpr int Bins = 1024;
constexpr double Nyquist = 22050;
constexpr double SampleRate = 44100;
constexpr double Dt = 256 / 44100.0;
constexpr double Pi = std::numbers::pi;

// .NET Math.Min / Math.Max: NaN wins, and -0 orders below +0.
template <class T>
T net_min(T a, T b) {
    if (a != b) return std::isnan(a) ? a : a < b ? a : b;
    return std::signbit(a) ? a : b;
}

template <class T>
T net_max(T a, T b) {
    if (a != b) return std::isnan(a) ? a : b < a ? a : b;
    return std::signbit(b) ? a : b;
}

double clamp01(double v) { return v < 0.01 ? 0 : v > 0.99 ? 1 : v; }

double wrap(double p) { return p - std::floor(p / (2 * Pi)) * 2 * Pi; }

double wrap_near(double a, double reference) { return a - round_even((a - reference) / (2 * Pi)) * 2 * Pi; }

template <class T>
T read(std::string_view data, int offset) {
    T v;
    std::memcpy(&v, data.data() + offset, sizeof v);
    return v;
}

int index_of(std::string_view data, std::string_view pattern, int from) {
    size_t i = data.find(pattern, from);
    return i == std::string_view::npos ? -1 : static_cast<int>(i);
}

std::vector<int> offsets(std::string_view data, std::string_view tag, int from, int to) {
    std::vector<int> result;
    for (int i = index_of(data, tag, from + 1); i >= 0 && i < to; i = index_of(data, tag, i + 4)) result.push_back(i);
    return result;
}

Frame frame_at(std::string_view data, int offset) {
    return Frame::parse({reinterpret_cast<const uint8_t*>(data.data()) + offset, static_cast<size_t>(read<int32_t>(data, offset + 4))});
}

// VQM.vdb (FUN_18015ec80): per 'VQMu' unit its index and one 'VQMs' sample with a WAV and an SMS track.
std::vector<std::pair<int, VqmItem>> read_vdb(std::string_view data) {
    std::vector<std::pair<int, VqmItem>> result;
    for (int u = index_of(data, "VQMu", 0); u >= 0; u = index_of(data, "VQMu", u + 4)) {
        int index = read<int32_t>(data, u + 16);
        int s = index_of(data, "VQMs", u);
        int size = read<int32_t>(data, s + 4);
        float pitch = read<float>(data, s + 16);
        int frames = read<int32_t>(data, s + 16 + 4 + 4 + 8 + 2);
        auto tracks = offsets(data, "GTRK", s, s + size);
        int wav_size = read<int32_t>(data, tracks[0] + 4), sms_size = read<int32_t>(data, tracks[1] + 4);
        auto pcm = frame_at(data, offsets(data, "FRM2", tracks[0], tracks[0] + wav_size).front()).samples;
        auto sms_offsets = offsets(data, "FRM2", tracks[1], tracks[1] + sms_size);
        std::vector<Frame> sms;
        for (int k = 0; k < frames && k < static_cast<int>(sms_offsets.size()); k++) sms.push_back(frame_at(data, sms_offsets[k]));
        result.emplace_back(index, VqmItem(pitch, std::move(sms), pcm));
    }
    return result;
}

// CEnvelope type 3 (FUN_18011d700 / FUN_18011acc0): points over x in 0..1, linear or cubic Lagrange in index space.
class VqmEnvelope {
public:
    explicit VqmEnvelope(bool cubic) : cubic_(cubic) {}

    std::vector<double> x{0, 1};
    std::vector<double> y{0, 0};

    void add(double px, double py) {
        py = std::clamp(py, -20000.0, 20000.0);
        if (px <= 0) {
            y[0] = py;
            return;
        }
        if (px >= 1) {
            y.back() = py;
            return;
        }
        for (size_t i = 0; i < x.size(); i++) {
            if (std::abs(x[i] - px) < 1e-12) {
                y[i] = py;
                return;
            }
            if (x[i] > px) {
                x.insert(x.begin() + i, px);
                y.insert(y.begin() + i, py);
                return;
            }
        }
    }

    double operator[](double v) const {
        int n = static_cast<int>(x.size());
        if (v <= 0) return y[0];
        if (v >= 1) return y.back();
        int r = 1;
        while (x[r] <= v) r++;
        int i = r - 1;
        if (x[i] == v) return y[i];
        double f = (v - x[i]) / (x[r] - x[i]);
        if (!cubic_) return y[i] + (y[r] - y[i]) * f;
        int im1 = std::max(i - 1, 0), ip1 = std::min(i + 1, n - 1), ip2 = std::min(i + 2, n - 1);
        double f2 = f * f, f3 = f2 * f;
        return (-f3 + 3 * f2 - 2 * f) / 6 * y[im1] + (f3 - 2 * f2 - f + 2) / 2 * y[i] + (-f3 + f2 + 2 * f) / 2 * y[ip1] +
               (f3 - f) / 6 * y[ip2];
    }

private:
    bool cubic_;
};

VqmEnvelope target_envelope(const std::vector<double>& freq, const std::vector<double>& amp) {
    VqmEnvelope e(true);
    double f0 = freq[0];
    for (int i = 0; i < static_cast<int>(freq.size()); i++) {
        if (freq[i] <= 0) continue;
        if (Nyquist < freq[i]) break;
        e.add((i + 1) * f0 / Nyquist, amp[i]);
    }
    e.add(0, e.y[1] - 3);
    e.add(1, e.y[e.y.size() - 2] - 3);
    return e;
}

double bessel_i0(double x) {
    double sum = 1, term = 1, q = x * x / 4;
    for (int k = 1; k < 50; k++) {
        term *= q / (k * k);
        sum += term;
        if (term < sum * 1e-16) break;
    }
    return sum;
}

// FUN_180152ae0: 16-tap polyphase interpolation. DSE's coefficient table equals a Kaiser-windowed sinc
// (cutoff 0.954, β 5.19, half-width 8) to 2.4e-4; it is computed here at 1/256-sample phases.
const std::vector<float>& resampler_table() {
    static const std::vector<float> table = [] {
        const double cutoff = 0.954, beta = 5.19, half_width = 8;
        std::vector<float> t(257 * 16);
        double i0 = bessel_i0(beta);
        for (int p = 0; p <= 256; p++) {
            for (int k = 0; k < 16; k++) {
                double x = k - p / 256.0 - 7;
                double r = x / half_width;
                double window = std::abs(r) <= 1 ? bessel_i0(beta * std::sqrt(1 - r * r)) / i0 : 0;
                double sinc = x == 0 ? 1 : std::sin(Pi * cutoff * x) / (Pi * cutoff * x);
                t[p * 16 + k] = static_cast<float>(cutoff * sinc * window);
            }
        }
        return t;
    }();
    return table;
}

void resample(const std::vector<float>& pcm, double start, double step, std::vector<double>& output) {
    const auto& resampler = resampler_table();
    for (int i = 0; i < static_cast<int>(output.size()); i++) {
        double p = start + i * step;
        int idx = static_cast<int>(std::floor(p));
        double frac = p - idx;
        int phase = static_cast<int>(frac * 256);
        double w = frac * 256 - phase;
        double sum = 0;
        for (int t = 0; t < 16; t++) {
            int j = idx + t;
            if (j < 0 || j >= static_cast<int>(pcm.size())) continue;
            double h = resampler[phase * 16 + t] * (1 - w) + resampler[(phase + 1) * 16 + t] * w;
            sum += pcm[j] * h;
        }
        output[i] = sum * 32768;
    }
}

struct Analyser {
    std::vector<double> window;
    RealFourierTransform fft;
    std::mutex mutex;
};

// FUN_18014ab30 mode 0 with window type 10 (a Kaiser window, β 9.437, to 2.4e-3), normalised to sum 2:
// zero-phase real FFT of length samples - 1; dB re 32768 and phase per bin.
std::pair<std::vector<double>, std::vector<double>> analyse(const std::vector<double>& segment) {
    static std::mutex analysers_mutex;
    static std::unordered_map<int, std::unique_ptr<Analyser>> analysers;
    int count = static_cast<int>(segment.size());
    Analyser* analyser;
    {
        std::lock_guard lock(analysers_mutex);
        auto& slot = analysers[count];
        if (!slot) {
            std::vector<double> w(count);
            double i0 = bessel_i0(9.437), sum = 0;
            for (int i = 0; i < count; i++) {
                double r = 2.0 * i / (count - 1) - 1;
                w[i] = bessel_i0(9.437 * std::sqrt(net_max(0.0, 1 - r * r))) / i0;
                sum += w[i];
            }
            for (int i = 0; i < count; i++) w[i] /= sum * 0.5;
            slot.reset(new Analyser{std::move(w), RealFourierTransform(count - 1), {}});
        }
        analyser = slot.get();
    }
    int c = (count - 1) / 2;
    std::vector<double> buffer(count - 1);
    for (int i = 0; i < c; i++) {
        buffer[i] = segment[c + i] * analyser->window[c + i];
        buffer[c + i] = segment[i] * analyser->window[i];
    }
    std::vector<std::complex<double>> spectrum(c + 1);
    {
        std::lock_guard lock(analyser->mutex);
        analyser->fft.forward(buffer, spectrum);
    }
    std::vector<double> db(c + 1), ph(c + 1);
    for (int b = 0; b <= c; b++) {
        double m = std::abs(spectrum[b]);
        db[b] = m > 0 ? 20 * std::log10(m / 32768) : NoPitch;
        ph[b] = std::atan2(spectrum[b].imag(), spectrum[b].real());
    }
    return {std::move(db), std::move(ph)};
}

void pulse_gate(std::vector<double>& segment, double f0, double t_pulse, int half, double level) {
    double c = 0.02;
    if (level > 0.5) {
        double t = (level - 0.5) * 2;
        c = t * 0.98 * t + 0.02;
    }
    double x = t_pulse * f0;
    if (t_pulse < 0) x += 1;
    x -= half / SampleRate * f0;
    x -= std::floor(x);
    double inc = f0 / SampleRate;
    for (double& sample : segment) {
        double s = x > 0.65 ? (x - 0.65) / 0.97 : x < 0.62 ? (x + 0.35) / 0.97 : 0;
        double u = 1 - 2 * std::abs(s - 0.5);
        double w = std::sqrt(net_max(std::sin((u - 0.5) * Pi) * 0.5 + 0.5, 0.0));
        sample *= w * (1 - c) + c;
        x += inc;
        if (x >= 1) x -= 1;
    }
}

std::tuple<const Frame*, const Frame*, double> frames_at(const VqmItem& item, double ft) {
    const auto& t = item.times;
    int n = static_cast<int>(t.size());
    int i;
    if (ft < 1e-8) {
        i = 0;
    } else if (t[n - 1] - 1e-8 <= ft) {
        i = n - 1;
    } else {
        int k = static_cast<int>(std::lower_bound(t.begin(), t.end(), ft) - t.begin());
        i = std::max(k - 1, 0);
    }
    if (i + 1 < n) return {&item.frames[i], &item.frames[i + 1], (ft - t[i]) / Dt};
    return {&item.frames[i], &item.frames[i], 0};
}

double f0_at(const Frame& a, const Frame& b, double frac) {
    double ca = a.f0_cents, cb = b.f0_cents;
    double c = ca > NoPitch && cb > NoPitch ? ca + (cb - ca) * frac : ca > NoPitch ? ca : cb;
    return c <= NoPitch ? 0 : 440 * std::pow(2, c / 1200);
}

double env7(const Frame& f, double x) { return f.env7_x.empty() ? -200 : Epr::interpolate(f.env7_x, f.env7_y, x); }

// The sample player (FUN_1801570f0): a ping-pong loop through one sample, re-pitched to the voice and
// analysed per frame; harmonic lobes are copied onto the target harmonics with the target envelope and phases.
class VqmPlayer {
public:
    VqmPlayer(bool noise, const std::function<int()>& rand) : noise_(noise), rand_(&rand) {}

    bool ended = false;
    int last = 0;
    std::vector<double> re = std::vector<double>(Bins + 1);
    std::vector<double> im = std::vector<double>(Bins + 1);

    void init(const VqmUnit& unit, int idx) {
        const VqmItem& item = unit.items[idx];
        count_ = 0;
        pos_ = 0;
        dir_ = 1;
        lo_ = item.start;
        hi_ = item.end;
        ended = false;
        last = 0;
        map_.fill(0);
        counter_.fill(0);
    }

    void update(const VqmUnit& unit, int idx, double f0, double t_pulse, const std::vector<double>& phase, const VqmEnvelope& target,
                double level, int run) {
        bool noise = noise_;
        const VqmItem& item = unit.items[idx];
        double start = item.start, end = item.end;
        if (level <= 0) {
            last = 0;
            count_ = 0;
            return;
        }
        if (pos_ < start + 3 * Dt) {
            pos_ = start + 3 * Dt;
            dir_ = 1;
        }
        if (end - 3 * Dt < pos_) {
            pos_ = end - 3 * Dt;
            dir_ = -1;
        }
        auto [fa, fb, frac] = frames_at(item, pos_ - 128 * Dt);
        double f0s = f0_at(*fa, *fb, frac);
        double ratio = f0s > 0 ? net_min(f0 / f0s, 32.0) : 32;
        double inverse = 1 / ratio;
        int os = 1;
        if (noise) {
            inverse = 1;
        } else {
            os = inverse >= 1 ? 1 : inverse >= 0.5 ? 2 : 4;
        }
        int samples = 2048 * os + 1, half = (samples - 1) / 2;
        pos_ += Dt / inverse * dir_;
        double sdir = dir_;
        if (start + Dt > pos_) {
            pos_ = start + Dt;
            dir_ = 1;
            sdir = 1;
        }
        if (pos_ > end - Dt) {
            pos_ = end - Dt;
            dir_ = -1;
            sdir = -1;
        }
        double step = 1 / inverse / os * sdir;
        double look = pos_ + half * step / SampleRate;
        double span = end - start;
        if (sdir <= 0) {
            if (lo_ > look) {
                dir_ = 1;
                if (unit.random_bounds) hi_ = end - (*rand_)() / 32767.0 * 0.25 * span;
                step = -step;
            }
        } else if (look > hi_) {
            dir_ = -1;
            if (unit.random_bounds) lo_ = (*rand_)() / 32767.0 * 0.25 * span + start;
            step = -step;
        }
        std::tie(fa, fb, frac) = frames_at(item, pos_ - 128 * Dt);
        frac = static_cast<float>(frac);
        double f0s2 = f0_at(*fa, *fb, frac);
        double centre = static_cast<float>(SampleRate * pos_);
        double first = -half * step + centre;
        std::vector<double> segment(samples);
        if (!noise) {
            resample(item.pcm, first - 8 + 1, step, segment);
        } else {
            int i0 = static_cast<int>(first);
            for (int i = 0; i < samples; i++) {
                int j = dir_ <= 0 ? i0 - i : i0 + i;
                segment[i] = j >= 0 && j < static_cast<int>(item.pcm.size()) ? item.pcm[j] * 32768.0 : 0;
            }
            pulse_gate(segment, f0, t_pulse, half, level);
        }
        auto [sdb, sph] = analyse(segment);
        int nbs = static_cast<int>(sdb.size()) - 1;
        int ncount = 0;
        std::vector<double> pf(500);
        if (!noise) {
            ncount = 350;
            for (int i = 0; i < 350; i++) {
                if (Nyquist < (i + 1) * f0s2 || os * Nyquist < (i + 1) * f0s2 / inverse) {
                    ncount = i + 1;
                    break;
                }
            }
            for (int i = 0; i < ncount - 1; i++) pf[i] = (i + 1) * f0s2 / inverse;
        }
        int harmonics = std::min(500, static_cast<int>(Nyquist / f0));
        VqmEnvelope source(!noise);
        if (noise) {
            source.add(0, -37);
            source.add(1, -37);
        } else {
            for (int i = 0; i < ncount; i++) {
                double fh = (i + 1) * f0;
                double xs = fh * inverse / Nyquist;
                double va = env7(*fa, xs), vb = env7(*fb, xs);
                source.add(fh / (os * Nyquist), (vb - va) * frac + va);
            }
            source.add(0, source.y[1] - 3);
            source.add(1, source.y[source.y.size() - 2] - 3);
        }
        std::vector<double> db(nbs + 1, -200.0);
        std::vector<double> ph(nbs + 1);
        if (noise) {
            for (int b = 0; b <= Bins; b++) {
                double x = static_cast<double>(b) / Bins;
                db[b] = target[x] - source[x] + sdb[b];
                ph[b] = sph[b];
            }
        } else {
            lobes(f0, inverse, os, nbs, *fa, *fb, frac, phase, target, source, sdb, sph, ncount, pf, db, ph, run, harmonics);
        }
        int top = std::min(static_cast<int>(harmonics * f0 / Nyquist * Bins), Bins);
        int limit = static_cast<int>(top * inverse * os);
        if (limit < top) top = limit;
        int low = noise ? 0 : static_cast<int>(f0 * 0.5 / Nyquist * Bins);
        last = top;
        std::fill(re.begin(), re.end(), 0.0);
        std::fill(im.begin(), im.end(), 0.0);
        for (int b = low; b <= top; b++) {
            double a = db[b] <= NoPitch ? 0 : std::exp(db[b] * 0.1151292546497) * 32768;
            re[b] = std::cos(ph[b]) * a;
            im[b] = std::sin(ph[b]) * a;
        }
        count_++;
    }

private:
    // FUN_1801598a0, harmonic mode: target harmonic k takes the lobe of sample harmonic map[k] ≈ k / ratio
    // (formant preserving), corrected by target minus sample envelope and rotated onto the target phase.
    void lobes(double f0, double inverse, int os, int nbs, const Frame& fa, const Frame& fb, double frac, const std::vector<double>& phase,
               const VqmEnvelope& target, const VqmEnvelope& source, const std::vector<double>& sdb, const std::vector<double>& sph, int ncount,
               const std::vector<double>& pf, std::vector<double>& db, std::vector<double>& ph, int run, int harmonics) {
        if (run < 2 || count_ == 0) {
            map_.fill(0);
            counter_.fill(0);
        }
        float q = static_cast<float>(inverse - 1) / 0.05f + 0.5f;
        q = std::floor(q) * 0.05f + 1;
        q = net_max(0.05f, q);
        for (int k = 0; k < harmonics; k++) {
            int next = static_cast<int>(k / q + 0.5f);
            if (counter_[k] == 0) {
                map_[k] = next;
            } else if (map_[k] != next && counter_[k] > 10) {
                map_[k] = next;
                counter_[k] = 0;
            }
            counter_[k]++;
            if (map_[k] > 0x1f2) map_[k] = 499;
        }
        double top = os * Nyquist;
        for (int k = 0; k < harmonics; k++) {
            int j = map_[k];
            if (!(j < ncount - 1 && pf[j] > 0)) continue;
            double fk = (k + 1) * f0, fj = (j + 1) * f0;
            if (top < fj) return;
            double lo_bin = (k + 0.5) * f0 / Nyquist * Bins, hi_bin = (k + 1.5) * f0 / Nyquist * Bins;
            int i21 = static_cast<int>(lo_bin + 0.5), i19 = std::min(static_cast<int>(hi_bin + 0.5), Bins + 1);
            int i8 = std::min(static_cast<int>(hi_bin), Bins + 1);
            if (i19 <= i21) i21 = i19;
            int i9 = static_cast<int>(lo_bin + 1);
            if (i19 <= i9) i9 = i19;
            if (i21 <= i9) i9 = i21;
            int i7 = std::max(i19 + 1, i8);
            double src_bin = fj / top * nbs;
            int shift = static_cast<int>(src_bin + 0.5) - static_cast<int>(fk / Nyquist * Bins + 0.5);
            int i25 = std::min(nbs + 1, i7 + shift);
            int i8s = std::min(shift + i9, i25);
            int i10 = std::max(0, i8s);
            if (!(i9 < i7 && i10 < i25 && i7 - i9 == i25 - i10)) continue;
            double phs;
            if (!fa.freq.empty() && !fb.freq.empty() && j < static_cast<int>(fa.freq.size()) && fa.freq[j] > 0 && fb.f0_cents > NoPitch &&
                fb.freq[j] > 0) {
                double adv = (fb.freq[j] + fa.freq[j]) * Pi * Dt;
                double pa = fa.phase[j];
                double pa_adv = wrap(adv + pa);
                double pb = wrap_near(fb.phase[j], pa_adv);
                phs = wrap((frac * adv + pa + (pb - pa_adv) * frac) * dir_);
            } else {
                int b0 = std::clamp(static_cast<int>(src_bin), 0, nbs), b1 = std::min(b0 + 1, nbs);
                double v0 = sph[b0], v1 = wrap_near(sph[b1], v0);
                phs = wrap((j + 1) * wrap((v1 - v0) * (src_bin - static_cast<int>(src_bin)) + v0));
            }
            double pht = k < static_cast<int>(phase.size()) ? wrap(phase[k]) : 0;
            double rot = wrap_near(pht, phs) - phs;
            double mid = target[fk / Nyquist] - source[fj / top];
            double prev = target[(fk - f0) / Nyquist] - source[(fj - f0) / top];
            double next2 = target[(fk + f0) / Nyquist] - source[(fj + f0) / top];
            for (int d = i21; d < i19; d++) {
                double t = (d * Nyquist / Bins - (fk - f0)) / f0;
                double delta = t >= 1 ? (next2 - mid) * (t - 1) + mid : (mid - prev) * t + prev;
                int src = d + (i10 - i21);
                if (src < 0 || src > nbs || d >= static_cast<int>(db.size())) continue;
                db[d] = delta + sdb[src];
                ph[d] = wrap(sph[src] + rot);
            }
        }
    }

    bool noise_;
    const std::function<int()>* rand_;
    int count_ = 0;
    double pos_ = 0, dir_ = 1, lo_ = 0, hi_ = 0;
    std::array<int, 500> map_{};
    std::array<int, 500> counter_{};
};

}

class VqmObject {
public:
    VqmObject(const VqmUnit& unit, const std::function<int()>& rand, bool noise_mode) : unit_(unit), a_(noise_mode, rand), b_(noise_mode, rand) {}
    virtual ~VqmObject() = default;

    // FUN_180158e40: choose the sample nearest the voice's f0 with hysteresis, cross-fading over 4 frames.
    void prepare(double f0, double t_pulse, int run, const std::vector<double>& phase, const VqmEnvelope& target, double level) {
        double l2 = clamp01(map_level(clamp01(level)));
        if (run < 2) current_ = -1;
        const auto& items = unit_.items;
        int count = static_cast<int>(items.size());
        int best = 0;
        for (int i = 1; i < count; i++) {
            if (std::abs(f0 - items[i].pitch) < std::abs(f0 - items[best].pitch)) best = i;
        }
        int idx = best;
        if (best >= 1 && best == current_ + 1 && (f0 - items[current_].pitch) / (items[best].pitch - items[current_].pitch) < 0.75) {
            idx = current_;
        } else if (best < count - 1 && best == current_ - 1 && (f0 - items[best].pitch) / (items[current_].pitch - items[best].pitch) > 0.25) {
            idx = current_;
        }
        if (l2 > 0) {
            if (idx == current_ || current_ == -1) {
                if (run < 2 || current_ == -1) a_.init(unit_, idx);
                a_.update(unit_, idx, f0, t_pulse, phase, target, l2, run);
                crossfade_ = 0;
            } else if (crossfade_count_ < 4) {
                if (crossfade_count_ == 0) {
                    crossfade_count_ = 1;
                    std::swap(a_, b_);
                    a_.init(unit_, idx);
                }
                a_.update(unit_, idx, f0, t_pulse, phase, target, l2, run);
                b_.update(unit_, current_, f0, t_pulse, phase, target, l2, run);
                crossfade_ = (4 - crossfade_count_) * 0.25;
                crossfade_count_++;
            } else {
                crossfade_count_ = 0;
                current_ = idx;
                a_.update(unit_, idx, f0, t_pulse, phase, target, l2, run);
                crossfade_ = 0;
            }
        } else {
            idx = -1;
            current_ = -1;
            a_.last = b_.last = 0;
        }
        if (current_ == -1) current_ = idx;
    }

    virtual bool apply(std::vector<double>& re, std::vector<double>& im, double level, double f0, const std::vector<double>& amp,
                       std::vector<double>& gains) = 0;

protected:
    virtual double map_level(double level) const { return level; }

    std::tuple<std::vector<double>, std::vector<double>, int> spectrum() const {
        if (crossfade_ <= 0) return {a_.re, a_.im, a_.last};
        int n = std::min(a_.last, b_.last);
        std::vector<double> re(Bins + 1), im(Bins + 1);
        for (int i = 0; i <= n; i++) {
            re[i] = (1 - crossfade_) * a_.re[i] + crossfade_ * b_.re[i];
            im[i] = (1 - crossfade_) * a_.im[i] + crossfade_ * b_.im[i];
        }
        return {std::move(re), std::move(im), n};
    }

    const VqmUnit& unit_;
    VqmPlayer a_, b_;
    double crossfade_ = 0;

private:
    int current_ = -1;
    int crossfade_count_ = 0;
};

namespace {

class GrowlObject : public VqmObject {
public:
    GrowlObject(const VqmUnit& unit, const std::function<int()>& rand) : VqmObject(unit, rand, false) {}

    // FUN_180158a60: scratch = w·L·V, gain on the main spectrum 1 - w·L.
    bool apply(std::vector<double>& re, std::vector<double>& im, double level, double f0, const std::vector<double>& amp,
               std::vector<double>& gains) override {
        double l = clamp01(level);
        if (l <= 0) return false;
        std::vector<double> w(Bins + 1);
        for (int i = 0; i <= Bins; i++) w[i] = weight(i * Nyquist / Bins, f0);
        int n0 = static_cast<int>(f0 * 0.5 / Nyquist * Bins);
        for (int i = 0; i < n0 && i <= Bins; i++) w[i] = 0;
        if (unit_.notches) notch(w, f0, static_cast<int>(amp.size()));
        if (a_.ended) return false;
        auto [vre, vim, n] = spectrum();
        if (n < 0) return false;
        for (int i = 0; i <= n; i++) {
            re[i] = (w[i] * vre[i] + (1 - w[i]) * re[i]) * l + (1 - l) * re[i];
            im[i] = (w[i] * vim[i] + (1 - w[i]) * im[i]) * l + (1 - l) * im[i];
            gains[i] *= (1 - w[i]) * l + (1 - l);
        }
        return true;
    }

protected:
    // FUN_180155f00: a ramp from 0 to 1 over 0 .. 2.5 f0.
    virtual double weight(double f, double f0) const { return net_min(f / (2.5 * f0), 1.0); }

private:
    // FUN_1801580e0: the voice's own partials up to 5 kHz stay, ±1 bin around each.
    static void notch(std::vector<double>& w, double f0, int harmonics) {
        const int half = 1;
        for (int k = 0; k < harmonics; k++) {
            double fh = (k + 1) * f0;
            if (fh > 5000) continue;
            int c = static_cast<int>(fh / Nyquist * Bins);
            int i17 = std::max(0, c - half), i19 = std::max(0, c - 2 * half);
            int i11 = std::min(c + half, Bins), i16 = std::min(c + 2 * half, Bins);
            for (int x = i19; x < i17; x++) w[x] *= static_cast<double>(i17 - x) / half;
            for (int x = i17; x <= i11; x++) w[x] = 0;
            for (int x = i11 + 1; x <= i16; x++) w[x] *= static_cast<double>(x - i11) / half;
        }
    }
};

// CVQMTense (Exciter): up to 0.5 an overall gain from -12 dB to 0 dB, above it growl-style replacement.
class TenseObject final : public GrowlObject {
public:
    TenseObject(const VqmUnit& unit, const std::function<int()>& rand) : GrowlObject(unit, rand) {}

    bool apply(std::vector<double>& re, std::vector<double>& im, double level, double f0, const std::vector<double>& amp,
               std::vector<double>& gains) override {
        double l = clamp01(level);
        if (l > 0.5) return GrowlObject::apply(re, im, level, f0, amp, gains);
        double g = std::pow(10, -12 / 20.0) + (1 - std::pow(10, -12 / 20.0)) * l / 0.5;
        for (size_t i = 0; i < re.size(); i++) {
            re[i] *= g;
            im[i] *= g;
            gains[i] *= g;
        }
        return false;
    }

protected:
    double map_level(double level) const override { return level <= 0.5 ? 0 : (level - 0.5) * 2; }
    double weight(double f, double) const override { return net_min(f / 1500, 1.0); }
};

// CVQMBreathiness (FUN_180153f50): pulse-gated breath noise on the voice's envelope; above 0.5 the harmonics fade.
class BreathObject final : public VqmObject {
public:
    BreathObject(const VqmUnit& unit, const std::function<int()>& rand) : VqmObject(unit, rand, true) {}

    bool apply(std::vector<double>& re, std::vector<double>& im, double level, double f0, const std::vector<double>& amp,
               std::vector<double>& gains) override {
        double l = clamp01(level);
        if (l <= 0) return false;
        fit(f0, amp);
        double local = f0 > 880 ? std::pow(10, -(f0 / 300) / 20) : 1;
        int n = a_.last;
        if (n < 0) return false;
        for (int i = 0; i <= n; i++) {
            double f = i * Nyquist / Bins;
            double x = std::log2(net_max(f / f0, 0.25));
            double att = std::clamp(ca_ * x * x + cb_ * x + cc_, -10.0, 70.0);
            if (x > vertex_) att = 0;
            if (x < 1) att += (1 - x) * 40;
            if (f < 500) att += (500 - f) * 30 / 500;
            if (l < 0.5) att += (1 - 2 * l) * 35;
            if (att > 0) att = net_max(att - 10, 0.0);
            if (ca_ == 0 && cb_ == 0 && cc_ == 0) att = 70;
            double g1 = std::pow(10, -att / 20), g2 = 1;
            if (l > 0.5) {
                double t = (l - 0.5) * 2;
                t *= t;
                double u = std::clamp((f - f0 * 1.5) / (f0 * 3 - 2 * f0 * t), 0.0, 1.0);
                g2 = std::pow(10, -t * 60 / 20 * u);
                if (t > 0.5) g2 *= std::pow(10, -2 * (t - 0.5));
                if (t > 0.95) g2 *= std::pow(10, -2 * (t - 0.95) / 0.05);
                double lg = std::log10(g1);
                g1 = std::pow(10, (-lg * 20 * t + lg * 20) / 20) * std::pow(10, -0.6 * t);
                double kk = net_min((f0 - 200) / 200, 1.0) * 15 + 30;
                if (f < 600) g1 *= std::pow(10, -t * kk * (600 - f) / 600 / 20);
                if (f < 1200) g1 *= std::pow(10, -t * kk * (1200 - f) / 1200 / 20);
            }
            if (l < 0.05) g1 *= l / 0.05;
            re[i] = g1 * a_.re[i] * local + g2 * re[i];
            im[i] = g1 * a_.im[i] * local + g2 * im[i];
            gains[i] *= g2;
        }
        return true;
    }

private:
    // The voice's harmonic roll-off fitted as a parabola in log2(harmonic), mapped by a small fixed linear model.
    void fit(double f0, const std::vector<double>& amp) {
        int last = -1;
        for (int i = 0; i < static_cast<int>(amp.size()); i++) {
            if (amp[i] < 0) last = i;
        }
        int n = std::min(last, 80);
        if (n < 3) {
            ca_ = cb_ = cc_ = vertex_ = 0;
            return;
        }
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, t0 = 0, t1 = 0, t2 = 0;
        for (int k = 0; k < n; k++) {
            double x = std::log2(k + 1), y = amp[k + 1] - amp[0];
            s0 += 1;
            s1 += x;
            s2 += x * x;
            s3 += x * x * x;
            s4 += x * x * x * x;
            t0 += y;
            t1 += x * y;
            t2 += x * x * y;
        }
        auto [c0, c1, c2] = solve(s0, s1, s2, s3, s4, t0, t1, t2);
        const double mn[] = {164.9172, -5.576662, -34.10657, -53.89128}, mx[] = {908.8176, 3.389454, 29.67065, 38.83302};
        const double v[] = {f0, c2, c1, c0};
        double z[4];
        for (int i = 0; i < 4; i++) z[i] = 2 * (v[i] - mn[i]) / (mx[i] - mn[i]) - 1;
        ca_ = (((z[0] * 0.08320447 - z[1] * 0.40914342 - z[2] * 0.9117354 - z[3] * 0.37238836 - 0.16460976) * 0.5 + 0.5) * 5.3147383) -
              0.81085086;
        cb_ = ((-z[0] * 0.01583292 + z[1] * 0.9575075 + z[2] * 1.3016287 + z[3] * 0.2640195 + 0.12449212) * 0.5 + 0.5) * 37.053696 - 36.989258;
        cc_ = ((-z[0] * 0.11468273 - z[1] * 1.3857381 - z[2] * 1.1482252 + z[3] * 0.16506788 + 0.07767369) * 0.5 + 0.5) * 87.50576 + 0.29807952;
        vertex_ = ca_ > 0 ? -cb_ * 0.5 / ca_ : 0;
    }

    static std::tuple<double, double, double> solve(double s0, double s1, double s2, double s3, double s4, double t0, double t1, double t2) {
        double m[3][4] = {{s0, s1, s2, t0}, {s1, s2, s3, t1}, {s2, s3, s4, t2}};
        for (int c = 0; c < 3; c++) {
            int p = c;
            for (int r = c + 1; r < 3; r++)
                if (std::abs(m[r][c]) > std::abs(m[p][c])) p = r;
            for (int k = 0; k < 4; k++) std::swap(m[c][k], m[p][k]);
            for (int r = 0; r < 3; r++) {
                if (r == c || m[c][c] == 0) continue;
                double f = m[r][c] / m[c][c];
                for (int k = 0; k < 4; k++) m[r][k] -= f * m[c][k];
            }
        }
        return {m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]};
    }

    double ca_ = 0, cb_ = 0, cc_ = 0, vertex_ = 0;
};

}

VqmItem::VqmItem(float pitch, std::vector<Frame> frames, const std::vector<int16_t>& samples)
    : pitch(pitch), frames(std::move(frames)), start(std::bit_cast<float>(0x3f3e37c6)),
      end(static_cast<float>((static_cast<int>(this->frames.size()) + 128) * 256.0 / 44100.0)) {
    for (const auto& f : this->frames) times.push_back(f.time);
    int n = static_cast<int>(samples.size());
    std::vector<float> x(n);
    for (int i = 0; i < n; i++) x[i] = samples[i] * 3.0517578e-05f;
    for (int i = 0; i < std::min(64, n); i++) {
        x[i] *= i * 0.015625f;
        x[n - 1 - i] *= i * 0.015625f;
    }
    pcm.resize(n + 2 * Pad);
    for (int j = 0; j < Pad; j++) {
        int m = j % (2 * n);
        pcm[Pad - 1 - j] = x[m < n ? m : 2 * n - 1 - m];
        pcm[Pad + n + j] = x[m < n ? n - 1 - m : m - n];
    }
    std::copy(x.begin(), x.end(), pcm.begin() + Pad);
}

VqmLibrary VqmLibrary::load(const DdiFile& ddi, const DdbFile& ddb, const std::optional<std::filesystem::path>& vdb_path) {
    VqmLibrary library;
    if (auto growl = ddi.vqm.find("GROWL"); growl != ddi.vqm.end() && !growl->second.parts.empty()) {
        std::vector<const Part*> parts;
        for (const Part& p : growl->second.parts) parts.push_back(&p);
        std::stable_sort(parts.begin(), parts.end(), [](const Part* a, const Part* b) { return a->pitch < b->pitch; });
        VqmUnit unit;
        unit.type = 1;
        unit.notches = true;
        // The engine reads the PCM from the SND tag, 9 samples early (vqm.md 2.1).
        for (const Part* p : parts) {
            std::vector<float> samples(p->sample_count);
            ddb.read_pcm(*p, -9, samples);
            std::vector<Frame> frames;
            for (int64_t offset : p->frames) frames.push_back(ddb.read_frame(offset));
            std::vector<int16_t> pcm(samples.size());
            for (size_t i = 0; i < samples.size(); i++) pcm[i] = static_cast<int16_t>(samples[i]);
            unit.items.emplace_back(p->pitch, std::move(frames), pcm);
        }
        library.growl = std::move(unit);
    }
    if (vdb_path && std::filesystem::is_regular_file(*vdb_path)) {
        std::string data = read_text(*vdb_path);
        for (auto& [index, item] : read_vdb(data)) {
            if (index == 2) library.tense = VqmUnit{2, {item}};
            if (index == 3) library.breath = VqmUnit{3, {item}};
        }
    }
    return library;
}

Vqm::Vqm(const VqmLibrary& library, std::function<int()> rand) : rand_(std::move(rand)) {
    if (library.growl) objects_.push_back(std::make_unique<GrowlObject>(*library.growl, rand_));
    if (library.tense) objects_.push_back(std::make_unique<TenseObject>(*library.tense, rand_));
    if (library.breath) objects_.push_back(std::make_unique<BreathObject>(*library.breath, rand_));
}

Vqm::~Vqm() = default;

std::optional<std::vector<std::complex<double>>> Vqm::process(std::vector<std::complex<double>>& main, const std::vector<double>& freq,
                                                                const std::vector<double>& amp, const std::vector<double>& phase, double acc,
                                                                int run, double growl, double exciter, double breathiness, double air) {
    if (objects_.empty() || freq.empty() || freq[0] <= 0) return std::nullopt;
    double f0 = freq[0];
    double t_pulse = acc / f0;
    std::vector<double> re(Bins + 1), im(Bins + 1), gains(Bins + 1, 1.0);
    VqmEnvelope target = target_envelope(freq, amp);
    bool any = false;
    for (auto& o : objects_) {
        double level = dynamic_cast<BreathObject*>(o.get()) ? net_max(breathiness, air) : dynamic_cast<TenseObject*>(o.get()) ? exciter : growl;
        o->prepare(f0, t_pulse, run, phase, target, level);
        any |= o->apply(re, im, level, f0, amp, gains);
    }
    for (int b = 0; b <= Bins && b < static_cast<int>(main.size()); b++) main[b] *= gains[b];
    if (!any) return std::nullopt;
    std::vector<std::complex<double>> result(Bins + 1);
    for (int b = 0; b <= Bins; b++) result[b] = {re[b], im[b]};
    return result;
}

}
