#include "openv5/synthesizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "openv5/dvqm.hpp"
#include "openv5/vqm.hpp"

namespace openv5 {

namespace {

constexpr int Hop = Synthesizer::Hop;
constexpr double SampleRate = Synthesizer::SampleRate;
constexpr int N = 2048;
constexpr int SourceN = 4096;
constexpr int Bins = N / 2 + 1;
constexpr int SourceBins = SourceN / 2 + 1;
constexpr double Nyquist = SampleRate / 2;
constexpr double WindowConstant = 2.787457;
constexpr double Pi = 3.14159265358979323846;

using Spectrum = std::vector<std::complex<double>>;

// The engine's min and max let a NaN through, which the loudness comparison relies on.
double nan_min(double a, double b) { return std::isnan(a) || std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : std::min(a, b); }

double hz(double cents) { return 440.0 * std::pow(2, cents / 1200.0); }

std::vector<double> make_analysis_window() {
    int n = N + 1;
    std::vector<double> a(n);
    double sum = 0;
    for (int i = 0; i < n; i++) {
        double t = 2 * Pi * i / (n - 1);
        a[i] = static_cast<float>(0.35874998569488525 - 0.488290011882782 * std::cos(t) + 0.14127999544143677 * std::cos(2 * t) -
                                  0.011680000461637974 * std::cos(3 * t));
        sum += a[i];
    }
    for (int i = 0; i < n; i++) a[i] /= sum * 0.5;
    return a;
}

const std::vector<double>& analysis_window() {
    static const std::vector<double> window = make_analysis_window();
    return window;
}

const std::vector<double>& synthesis_window() {
    static const std::vector<double> window = [] {
        const auto& a = analysis_window();
        double s90 = 2 * WindowConstant / a[N / 2];
        std::vector<double> w(2 * Hop);
        for (int m = 0; m < Hop; m++) {
            w[m] = std::pow(std::sin((1 - static_cast<double>(m) / Hop) * Pi / 2), 2) / (a[N / 2 + m] * s90);
            w[Hop + m] = std::pow(std::sin(static_cast<double>(m) / Hop * Pi / 2), 2) / (a[N / 2 - Hop + m] * s90);
        }
        return w;
    }();
    return window;
}

// FUN_180163f40: 220501 samples from MSVC rand() after srand(0x17).
const std::vector<float>& noise() {
    static const std::vector<float> samples = [] {
        MsvcRand rand(0x17);
        std::vector<float> result(0x6baaa / 2);
        for (auto& sample : result) {
            auto wrapped = static_cast<int16_t>(static_cast<uint16_t>(static_cast<int>((rand.next() / 32767.0 + 1.0) * -65536.0)));
            sample = static_cast<int16_t>(static_cast<uint16_t>(-0x8000 - wrapped));
        }
        return result;
    }();
    return samples;
}

double frac(double v) { return v - std::floor(v); }

int steady_length(const Part& part) {
    int sum = 0;
    for (const auto& s : part.segments) sum += s.steady_end - s.steady_start;
    return sum;
}

// The same segment's start / steady part / tail mapped linearly onto the other recording.
double warp_position(int t, const Segment& cur, const Segment& oth) {
    int e = cur.end - 1, se = cur.steady_end - 1, e2 = oth.end - 1, se2 = oth.steady_end - 1;
    int lo = std::min(oth.steady_start, se2);
    if (t < cur.steady_start) {
        return cur.steady_start == cur.start
                   ? oth.start
                   : static_cast<double>(t - cur.start) / (cur.steady_start - cur.start) * (lo - oth.start) + oth.start;
    }
    if (t > se) return e == se ? se2 : se2 + static_cast<double>(t - se) / (e - se) * (e2 - se2);
    return se == cur.steady_start ? lo : lo + static_cast<double>(t - cur.steady_start) / (se - cur.steady_start) * (se2 - lo);
}

// min(6, from - target) per resonance; with a limit, the target is first clamped to limit + 6.
std::vector<double> offsets(const std::vector<Resonance>& from, const std::vector<Resonance>& target, const std::vector<Resonance>* limit) {
    size_t n = std::min(from.size(), target.size());
    if (limit) n = std::min(n, limit->size());
    std::vector<double> result(n);
    for (size_t i = 0; i < n; i++) {
        double t = limit ? std::min(target[i].amp_db, (*limit)[i].amp_db + 6) : target[i].amp_db;
        result[i] = std::min(6.0, from[i].amp_db - t);
    }
    return result;
}

Resonance lerp(const Resonance& a, const Resonance& b, double w) {
    return {a.freq + (b.freq - a.freq) * w, a.amp_db + (b.amp_db - a.amp_db) * w, a.bandwidth + (b.bandwidth - a.bandwidth) * w};
}

// FUN_1801ca5d0: pairs of list-0 resonances, the first list-1 resonance, excitation and residual envelope.
Epr pull_toward(const Epr& v, const Epr& target, double w) {
    Epr o = v;
    for (size_t i = 0; i < std::min(v.res0.size(), target.res0.size()); i++) o.res0[i] = lerp(v.res0[i], target.res0[i], w);
    if (!v.res1.empty() && !target.res1.empty()) o.res1[0] = lerp(v.res1[0], target.res1[0], w);
    if (v.has_excitation && target.has_excitation) {
        o.gain += (target.gain - v.gain) * w;
        o.depth += (target.depth - v.depth) * w;
        o.slope *= (target.slope / v.slope - 1) * w + 1;
    }
    if (!v.residual_x.empty() && !target.residual_x.empty()) {
        for (size_t i = 0; i < v.residual_x.size(); i++) {
            double y = v.residual_y[i];
            o.residual_y[i] = y + (Epr::interpolate(target.residual_x, target.residual_y, v.residual_x[i]) - y) * w;
        }
    }
    return o;
}

// FUN_18016fcb0: harmonic j sits at j f0 while the source still has a harmonic near j r.
std::vector<double> lattice(const Frame& source, double target_f0, double ratio) {
    const auto& source_freq = source.freq;
    int length = static_cast<int>(source_freq.size());
    int count = static_cast<int>(length / ratio);
    std::vector<double> freq(count);
    for (int j = 0; j < count; j++) {
        int idx = static_cast<int>(std::max((j + 1) * ratio - 1 + 0.5, 0.0));
        if (idx >= length) break;
        while (idx < length - 1 && source_freq[idx] <= 0) idx++;
        if (source_freq[idx] <= 0) continue;
        freq[j] = (j + 1) * target_f0;
        if (freq[j] > 0.95 * Nyquist) {
            if (j + 1 < count) freq[j + 1] = Nyquist + 1;
            break;
        }
    }
    return freq;
}

double brightness_factor(double v) {
    double p = 1 - v;
    if (p < 0.5) return std::exp(std::log(1.1764705) * (p + p)) * 0.85;
    return p == 0.5 ? 1 : std::exp(std::log(4.0) * (p + p - 1));
}

double formant_warp(double x, double f) {
    if (x == 0) return f;
    if (x <= 0 || f > 500) return (1 - x * 0.5) * f;
    return f > 200 ? f - x * 0.5 * f * ((f - 200) / 300) : f;
}

void apply_clearness(const std::vector<double>& freq, std::vector<double>& amp, double cle) {
    int count = static_cast<int>(freq.size());
    double total = 0;
    for (int i = 0; i < count - 1; i++) {
        double f = freq[i];
        if (f >= Nyquist) break;
        if (f <= 0) continue;
        double g = f >= 10000 ? 1 : std::exp(-2.3025851 * std::pow((f - 10000) / 5000, 2));
        double add = g * 30 * cle;
        total += add * std::max(freq[i + 1] - f, 0.0);
        amp[i] += add;
    }
    double sub = total / Nyquist * 0.08;
    for (int i = 0; i < count - 1; i++)
        if (freq[i] > 0 && freq[i] < Nyquist) amp[i] -= sub;
}

// FUN_18016ce20 amplitude block with BRI (FUN_180165e90), the formant warp (FUN_180169cf0) and CLE (FUN_180166170).
std::vector<double> amplitudes(Epr epr, std::vector<double>& freq, double ratio, const FrameRequest& request, double gender) {
    double bri = brightness_factor(request.brightness);
    if (epr.has_excitation) epr.slope *= bri;
    double g = gender - 0.5;
    double warp = gender <= 0.5 ? -4 * g * g : 4 * g * g;
    std::vector<double> amp(freq.size(), Frame::EmptySlot);
    for (size_t i = 0; i < freq.size(); i++) {
        double f = freq[i];
        if (f <= 0) continue;
        if (f > Nyquist) {
            std::fill(freq.begin() + i, freq.end(), 0.0);
            break;
        }
        double db = epr.db(formant_warp(warp, f));
        if (i == 0 && ratio > 1) db = std::max(db, epr.db(f / ratio));
        amp[i] = db;
        if (db <= NoPitch) freq[i] = 0;
    }
    double cle = request.clearness + std::max(0.0, bri - 1) * 0.125;
    if (cle > 0) apply_clearness(freq, amp, cle);
    return amp;
}

// findLowestStationarySample takes stationaries of at least round(0.1161 s / frame) = 20 frames.
float lowest_pitch(const Part& part, bool stationary) {
    float lowest = std::numeric_limits<float>::infinity();
    for (const auto& p : part.unit->parts)
        if (!stationary || p.frame_count() >= 20) lowest = std::min(lowest, p.pitch2);
    return lowest;
}

int bit_length(int v) {
    int n = 0;
    while (v > 0) {
        n++;
        v >>= 1;
    }
    return n;
}

// FUN_18016ce20 tail: every bin copies the source spectrum around a source harmonic, rescaled and rotated.
void voiced(const Frame& source, const Spectrum& xs, double target_f0, double ratio, const std::vector<double>& amp,
            const std::vector<double>& phase, Spectrum& spectrum) {
    const auto& source_freq = source.freq;
    const auto& source_amp = source.amp;
    const auto& source_phase = source.phase;
    int n_source = 0;
    while (n_source < static_cast<int>(source_freq.size()) && source_freq[n_source] > 0) n_source++;
    if (n_source == 0) return;
    double f0s = source.f0_hz();
    int nh = std::min(static_cast<int>(amp.size()), 499);
    std::vector<int> index(nh + 1);
    Spectrum rotation(nh + 1);
    std::vector<char> present(nh + 1);
    for (int h = 1; h <= nh; h++) {
        if (amp[h - 1] == Frame::EmptySlot || h * target_f0 >= Nyquist) continue;
        int i = std::max(1, static_cast<int>(std::round(h * ratio))) - 1;
        if (i >= n_source) continue;
        if (i < n_source - 1 && source_amp[i] + 10 < source_amp[i + 1]) i++;
        if (i > 0 && i < n_source - 1 && source_amp[i] + 10 < source_amp[i - 1]) i--;
        double d = phase[h - 1] - source_phase[i];
        d = d - std::floor((d + Pi) / (2 * Pi)) * 2 * Pi;
        double g = std::pow(10, (amp[h - 1] - source_amp[i]) / 20);
        if (std::isnan(g)) {
            std::fill(spectrum.begin(), spectrum.end(), 0.0);
            return;
        }
        index[h] = i;
        rotation[h] = {g * std::cos(d), g * std::sin(d)};
        present[h] = true;
    }
    double lo = std::min(0.5, ratio / 2) / ratio;
    double hi = 1 - lo;
    double bins_per_hz = (SourceN / 2) / Nyquist;
    for (int b = 0; b < Bins; b++) {
        double pos = b * SampleRate / N / target_f0;
        int h = static_cast<int>(pos + 0.5);
        if (h < 1 || h > nh || !present[h]) continue;
        double fr = pos - static_cast<int>(pos);
        double off;
        if (ratio == 1) {
            if (fr == 0.5) continue;
            off = fr;
        } else {
            double q;
            if (fr < lo) q = fr * ratio;
            else if (fr >= hi) q = 1 - (1 - fr) * ratio;
            else continue;
            off = fr >= 0.5 ? fr + (1 - std::pow(2 * (1 - fr), 3) * (1 - fr)) * (q - fr) : std::pow(2 * fr, 3) * fr * (fr - q) + q;
        }
        if (fr > 0.5) off -= 1;
        double sp = (f0s * (index[h] + 1) + off * f0s) * bins_per_hz;
        if (sp < 0 || sp > SourceBins - 1) continue;
        int k = static_cast<int>(sp);
        double t = sp - k;
        auto value = xs[k] * (1 - t) + xs[std::min(k + 1, SourceBins - 1)] * t;
        spectrum[b] += value * rotation[h];
    }
}

}

Synthesizer::Synthesizer(const DdiFile& ddi, const DdbFile& ddb, const VqmLibrary* vqm_library)
    : ddi_(ddi), ddb_(ddb), source_fft_(SourceN), output_fft_(N), source_buffer_(SourceN), pcm_(N + 1) {
    if (vqm_library) vqm_ = std::make_unique<Vqm>(*vqm_library, [this] { return rand_.next(); });
    reset_gender();
}

Synthesizer::~Synthesizer() = default;

std::vector<float> Synthesizer::render(std::span<const FrameRequest> requests) {
    const auto& window = synthesis_window();
    int count = static_cast<int>(requests.size());
    std::vector<float> output(static_cast<size_t>(count + 1) * Hop);
    std::vector<float> vqm_output(output.size());
    Spectrum spectrum(Bins);
    std::optional<std::vector<float>> pending;
    for (int k = 0; k < count; k++) {
        time_ = k * Hop / SampleRate;
        std::fill(spectrum.begin(), spectrum.end(), 0.0);
        vqm_spectrum_.reset();
        bool segment_end = k + 1 == count || requests[k + 1].part != requests[k].part || requests[k + 1].stationary != requests[k].stationary;
        double gain = build_spectrum(requests[k], segment_end, spectrum);
        int centre = k * Hop;
        auto block = inverse(spectrum);
        for (int i = 0; i < Hop; i++) {
            output[centre + i] += static_cast<float>(gain * block[i] * window[i] / 32768.0);
            if (centre - Hop + i >= 0) output[centre - Hop + i] += static_cast<float>(gain * block[N - Hop + i] * window[Hop + i] / 32768.0);
        }
        // The VQM spectrum has its own synthesizer whose overlap tail an unvoiced frame discards (FUN_180168940).
        if (pending && previous_f0_ > 0)
            for (int i = 0; i < Hop; i++) vqm_output[centre - Hop + i] += (*pending)[i];
        pending.reset();
        if (vqm_spectrum_) {
            auto vqm_block = inverse(*vqm_spectrum_);
            pending.emplace(Hop);
            for (int i = 0; i < Hop; i++) {
                (*pending)[i] = static_cast<float>(gain * vqm_block[i] * window[i] / 32768.0);
                if (centre - Hop + i >= 0)
                    vqm_output[centre - Hop + i] += static_cast<float>(gain * vqm_block[N - Hop + i] * window[Hop + i] / 32768.0);
            }
        }
    }
    // Each synthesizer clamps its samples to +-32765 (CSMSSynthesis::DoStepVoiceSynth); WriteOutputBuffer mixes the
    // attack / release samples into the voice's, adds the VQM synthesizer's and clamps the sum to +-32767.
    constexpr float Voice = 32765 / 32768.0f, Sum = 32767 / 32768.0f;
    for (auto& sample : output) sample = std::clamp(sample, -Voice, Voice);
    dvqm::mix(requests, output);
    for (size_t i = 0; i < output.size(); i++) output[i] = std::clamp(output[i] + std::clamp(vqm_output[i], -Voice, Voice), -Sum, Sum);
    return output;
}

double Synthesizer::build_spectrum(const FrameRequest& request, bool segment_end, Spectrum& spectrum) {
    double gain = std::log10(request.dynamics * 9 + 1) * ((request.velocity - 0.5) * 0.98 + 0.5);
    if (!request.part || request.position < 0 || request.part->frames.empty()) {
        previous_f0_ = 0;
        voiced_run_ = 0;
        leave_voiced();
        return gain;
    }
    const Part& part = *request.part;
    int k = std::min(static_cast<int>(std::floor(request.position)), part.frame_count() - 1);
    const Frame* source = &frame(part, k);
    Epr epr = epr_at(part, request.position, source, k);
    // GetSynthesisFrame prepares the EpR at the score's pitch; the attack / release pitch only moves the synthesis.
    double score_pitch = request.pitch_cents - (request.dvqm ? request.dvqm->cents : 0);
    double score_f0 = score_pitch <= NoPitch ? 0 : std::min(hz(score_pitch), Nyquist);
    if (source->voiced()) {
        epr = blend_pitch_variant(request, part, k, epr, score_pitch);
    } else {
        blend_smoothing_ = 0;
    }
    bool silence_half = ddi_.in_group("Silence", request.phoneme);
    Spectrum xs = source_spectrum(part, k);
    double target_f0 = request.pitch_cents <= NoPitch ? 0 : std::min(hz(request.pitch_cents), Nyquist);
    double ratio = target_f0 / source->f0_hz();
    if (!source->voiced() || request.frozen || silence_half || target_f0 <= 0 || !(ratio > 0.01 && ratio < 100)) {
        previous_f0_ = 0;
        voiced_run_ = 0;
        if (!request.stationary) articulation_tail_.reset();
        leave_voiced();
        unvoiced(request, xs, spectrum);
        return gain;
    }
    epr.gain += 6 * std::log2(transposition_ratio(request, part, score_f0, epr.f0_hz()));
    epr = hold_articulation(request, epr, part, request.position);
    if (request.junction_part && request.junction_weight != 0) {
        auto partner = junction_epr(request, score_f0, score_pitch);
        if (partner) epr = pull_toward(epr, *partner, std::abs(request.junction_weight));
    }
    auto freq = lattice(*source, target_f0, ratio);
    auto amp = amplitudes(epr, freq, ratio, request, gender(request, part, score_pitch));
    segment_ended_ |= segment_end;
    if (request.dvqm) request.dvqm->apply(freq, amp);
    accumulator_ = previous_f0_ <= 0 ? 0 : frac(accumulator_ + Hop / SampleRate * 0.5 * (target_f0 + previous_f0_));
    previous_f0_ = target_f0;
    auto phase = phases(freq, amp);
    voiced(*source, xs, target_f0, ratio, amp, phase, spectrum);
    voiced_run_++;
    if (vqm_)
        vqm_spectrum_ = vqm_->process(spectrum, freq, amp, phase, accumulator_, voiced_run_, request.growl, request.exciter,
                                      request.breathiness, request.air);
    return gain;
}

// FUN_18016a870 / FUN_1801753a0: the EpR at a fractional position, floor and ceil frames blended; when one of them is
// unvoiced the nearer one is used whole.
Epr Synthesizer::epr_at(const Part& part, double position, const Frame*& source, int& k) {
    double w = position - k;
    Epr epr = Epr::from(*source);
    if (w > 1e-8 && k + 1 < part.frame_count()) {
        const Frame& next = frame(part, k + 1);
        if (next.voiced() && source->voiced()) {
            epr = Epr::morph(epr, Epr::from(next), w);
        } else if (w > 0.5) {
            source = &next;
            k += 1;
            epr = Epr::from(*source);
        }
    }
    return epr;
}

// FUN_1801722c0: the EpR is pulled toward a recording of the same unit on the far side of the target pitch, by how
// far the target lies between the two recordings, less when the two differ in loudness by over 6 dB.
Epr Synthesizer::blend_pitch_variant(const FrameRequest& request, const Part& part, int k, const Epr& epr, double target) {
    if (!part.has_pitch() || target <= NoPitch) {
        blend_smoothing_ = 0;
        return epr;
    }
    double p0 = part.pitch;
    int segment = -1;
    for (size_t s = 0; s < part.segments.size() && segment < 0; s++)
        if (part.segments[s].start <= k && k < part.segments[s].end) segment = static_cast<int>(s);
    int length = steady_length(part);
    const Part* other = nullptr;
    double best = std::numeric_limits<double>::max();
    for (const auto& p : part.unit->parts) {
        if (&p == &part || !p.has_pitch() || p.segments.size() != part.segments.size()) continue;
        if (p0 <= target ? !(p0 + 100 < p.pitch) : !(p.pitch < p0 - 100)) continue;
        double cost = std::abs(part.reference - p.reference) / 0.3 * 0.25 + std::abs(p0 - p.pitch) / 100;
        if (part.segments.size() > 1 && length > 0) cost += std::abs(length - steady_length(p)) / static_cast<double>(length) * 0.25;
        if (cost < best) {
            best = cost;
            other = &p;
        }
    }
    if (!other) {
        blend_smoothing_ = 0;
        return epr;
    }
    double position;
    if (segment >= 0) {
        const Segment& cur = part.segments[segment];
        const Segment& oth = other->segments[segment];
        double ratio = static_cast<double>(cur.end - cur.start) / std::max(1, oth.end - oth.start);
        if (ratio < 0.33 || ratio > 3) {
            blend_smoothing_ = 0;
            return epr;
        }
        position = warp_position(k, cur, oth);
    } else {
        int a = part.frame_count() - 1, b = other->frame_count() - 1;
        position = b < a && a > 0 ? static_cast<double>(k) * b / a : k;
    }
    double w0 = std::clamp((target - p0) / (other->pitch - p0), 0.0, 1.0);
    int ko = std::clamp(static_cast<int>(std::floor(position)), 0, other->frame_count() - 1);
    const Frame* other_source = &frame(*other, ko);
    if (!other_source->voiced()) {
        blend_smoothing_ = 0;
        return epr;
    }
    Epr other_epr = epr_at(*other, std::min<double>(position, other->frame_count() - 1), other_source, ko);
    double w = w0, g27 = 0;
    if (request.stationary || segment < 0) {
        blend_smoothing_ = 0;
    } else {
        double ms_c = ddb_.mean_square(part, k * Hop, N + 1), ms_o = ddb_.mean_square(*other, ko * Hop, N + 1);
        double lc = nan_min(0, 20 * std::log10(ms_c) - loudness(part)[segment]);
        double lo = nan_min(0, 20 * std::log10(ms_o) - loudness(*other)[segment]);
        double m = std::clamp((std::abs(lc - lo) - 6) / 6, 0.0, 1.0);
        if (std::isnan(m)) m = 0;
        double d = m - blend_smoothing_;
        m = blend_smoothing_ + d / std::max(1.0, std::abs(d) / 0.3);
        blend_smoothing_ = m;
        w = w0 * (1 - m);
        auto level = [&](double x) { return (1 - x) * 10 * std::log10(ms_c) + x * 10 * std::log10(ms_o); };
        if (ms_c > 0 && ms_o > 0) g27 = std::min(level(w0), level(w)) - level(w);
    }
    if (w <= 0 && g27 == 0) return epr;
    Epr blended = Epr::morph(epr, other_epr, w);
    blended.f0_cents = epr.f0_cents;
    blended.gain += g27;
    return blended;
}

// FUN_180174170: per segment 10 log10 of the mean squared block energy, the blocks 256 samples long and (as the DLL
// addresses them in bytes) 128 samples apart from the segment start.
const std::vector<double>& Synthesizer::loudness(const Part& part) {
    auto [entry, added] = loudness_.try_emplace(&part);
    if (!added) return entry->second;
    auto& result = entry->second;
    result.resize(part.segments.size());
    for (size_t s = 0; s < result.size(); s++) {
        const Segment& seg = part.segments[s];
        double sum = 0;
        for (int k = seg.start; k < seg.end; k++) {
            double ms = ddb_.mean_square(part, 1024 + (k - seg.start) * 128, 256);
            sum += ms * ms;
        }
        result[s] = 10 * std::log10(sum / std::max(1, seg.end - seg.start));
    }
    return result;
}

// FUN_180165350 / FUN_18016bdb0: a stationary unit holds the EpR of the articulation before it (REF). Its list-0
// resonances are limited to the unit's own level + 6 dB, the step from the previous level fading over 15 frames;
// leaving it, the next articulation fades in from the last held frame (FUN_180166940 never runs).
Epr Synthesizer::hold_articulation(const FrameRequest& request, const Epr& own, const Part& part, double position) {
    bool continuing = previous_stationary_;
    bool chunk_start = request.stationary && (!continuing || &part != previous_part_ || std::abs(position - previous_position_ - 1) > 1e-6);
    bool leaving = !request.stationary && continuing;
    previous_stationary_ = request.stationary;
    previous_part_ = &part;
    previous_position_ = position;
    if (!request.stationary) {
        articulation_tail_ = own;
        if (leaving && last_held_) {
            fade_out_ = offsets(last_held_->res0, own.res0, nullptr);
            fade_out_count_ = 1;
            fade_out_window_ = request.region_frames / 2 >= 16 ? 15 : std::max(1, request.region_frames / 2);
        } else if (&part != fade_out_part_) {
            fade_out_.reset();
        }
        fade_out_part_ = &part;
        if (!fade_out_ || fade_out_count_ > fade_out_window_) return own;
        Epr o = own;
        double k = std::max(0.0, 1 - static_cast<double>(fade_out_count_) / fade_out_window_);
        for (size_t i = 0; i < std::min(o.res0.size(), fade_out_->size()); i++) o.res0[i].amp_db += k * (*fade_out_)[i];
        fade_out_count_++;
        return o;
    }
    fade_out_.reset();
    Epr reference = articulation_tail_ ? *articulation_tail_ : own;
    if (chunk_start) {
        const Epr& from = continuing && last_held_ ? *last_held_ : reference;
        fade_in_ = offsets(from.res0, reference.res0, &own.res0);
        fade_in_count_ = 1;
    }
    double w = std::max(0.0, 1 - fade_in_count_ / 15.0);
    for (size_t i = 0; i < std::min(reference.res0.size(), own.res0.size()); i++) {
        double limited = std::min(reference.res0[i].amp_db, own.res0[i].amp_db + 6);
        reference.res0[i].amp_db = limited + w * (i < fade_in_.size() ? fade_in_[i] : 0);
    }
    fade_in_count_++;
    reference.f0_cents = own.f0_cents;
    last_held_ = reference;
    return reference;
}

double Synthesizer::transposition_ratio(const FrameRequest& request, const Part& part, double target_f0, double source_f0) const {
    double r = target_f0 / source_f0;
    if (!request.stationary && r > 1 && part.pitch2 > NoPitch) r = std::min(r, 1.5 * target_f0 / hz(part.pitch2));
    return r;
}

// A stationary neighbour sounds as the held articulation EpR, not as its own recording.
std::optional<Epr> Synthesizer::junction_epr(const FrameRequest& request, double target_f0, double target_cents) {
    if (request.junction_stationary) return request.junction_weight < 0 ? last_held_ : std::nullopt;
    const Part& part = *request.junction_part;
    int k = static_cast<int>(std::clamp(std::nearbyint(request.junction_position), 0.0, part.frame_count() - 1.0));
    const Frame& source = frame(part, k);
    if (!source.voiced()) return std::nullopt;
    double smoothing = blend_smoothing_;
    Epr epr = blend_pitch_variant(FrameRequest{}, part, k, Epr::from(source), target_cents);
    blend_smoothing_ = smoothing;
    epr.gain += 6 * std::log2(transposition_ratio(request, part, target_f0, source.f0_hz()));
    return epr;
}

// GetApplyGenderFactor, not whispering: below the unit's lowest recording (PhoneticSegment +0x78) GEN rises by
// 1/5120 per cent, at most 0.15625; when the recording changes the value is faded in over 30 frames.
double Synthesizer::gender(const FrameRequest& request, const Part& part, double target) {
    double raw = request.gender, g = raw;
    double below = lowest_pitch(part, request.stationary) - target;
    if (below > 0) g = std::min(raw + std::min(below / 5120, 0.15625), 1.0);
    int i;
    if (part.pitch2 != gender_part_pitch_) {
        gender_start_ = gender_previous_ < 0 ? raw : gender_previous_;
        gender_delta_ = g - gender_start_;
        gender_part_pitch_ = part.pitch2;
        i = 0;
    } else if (gender_count_ < 30) {
        i = gender_count_;
    } else {
        return gender_previous_ = g;
    }
    double v = gender_delta_ * (i / 30.0) + gender_start_;
    g = (g - v) * (i / 30.0) + v;
    gender_count_ = i + 1;
    return gender_previous_ = g;
}

// RenderUnvoicedFrame resets the fade once a voiced frame has ended its segment (CDaisyCore2 +0x243c8).
void Synthesizer::leave_voiced() {
    if (segment_ended_) reset_gender();
    segment_ended_ = false;
}

void Synthesizer::reset_gender() {
    gender_part_pitch_ = NoPitch;
    gender_previous_ = gender_start_ = -1;
    gender_delta_ = 0;
    gender_count_ = std::numeric_limits<int>::max();
}

// FUN_18016ce20 phase block: pulse accumulator + minimum phase + jitter above 4 kHz.
std::vector<double> Synthesizer::phases(const std::vector<double>& freq, const std::vector<double>& amp) {
    if (!jitter_table_filled_) {
        for (int i = 0; i < 1000; i++) rand_.next();
        jitter_table_filled_ = true;
    }
    int count = static_cast<int>(freq.size());
    int m = std::min(1024, count);
    auto minimum = minimum_phase(freq, amp, m);
    std::vector<double> phase(count);
    for (int h = 1; h <= count; h++) {
        double jitter = 0;
        if (freq[h - 1] > 4000) jitter = (rand_.next() / 32767.0 - 0.5) * 2 * Pi * 0.2;
        double v = 2 * Pi * accumulator_ * h + (h <= m ? minimum[h - 1] : 0) + jitter;
        phase[h - 1] = v - std::floor(v / (2 * Pi)) * 2 * Pi;
    }
    return phase;
}

std::vector<double> Synthesizer::minimum_phase(const std::vector<double>& freq, const std::vector<double>& amp, int m) {
    int size = 2 * (1 << bit_length(m + 1));
    auto& fft = phase_ffts_.try_emplace(size, size).first->second;
    Spectrum spec(size / 2 + 1);
    constexpr double Ln10Over20 = 0.1151292546497;
    for (int h = 1; h <= m; h++)
        if (freq[h - 1] > 0 && amp[h - 1] != Frame::EmptySlot) spec[h] = std::max(amp[h - 1], -100.0) * Ln10Over20;
    if (m > 0 && freq[0] > 0) spec[0] = std::max(amp[0] + 13, -100.0) * Ln10Over20;
    std::vector<double> cepstrum(size);
    fft.inverse(spec, cepstrum);
    int half = size / 2;
    for (int i = 1; i < half; i++) {
        cepstrum[i] += cepstrum[size - i];
        cepstrum[size - i] = 0;
    }
    fft.forward(cepstrum, spec);
    std::vector<double> result(m);
    for (int h = 1; h <= m; h++) result[h - 1] = spec[h].imag();
    return result;
}

// FUN_18016e830: the recording's own spectrum with the dynamics gain, high-passed for fricatives.
void Synthesizer::unvoiced(const FrameRequest& request, const Spectrum& xs, Spectrum& spectrum) {
    double t = 0.6 - request.dynamics;
    if (t < 0) t *= 0.5;
    double gain = std::pow(10, -t * 5 / 20);
    for (int b = 0; b < Bins; b++) spectrum[b] = xs[2 * b] * gain;
    if (ddi_.in_group("UnvoicedFricatives", request.phoneme)) {
        double top = (Bins - 1.0) * 1000 / Nyquist + 0.5;
        double bottom = (Bins - 1.0) * 500 / Nyquist + 0.5;
        for (int b = 0; b < Bins && b < top; b++)
            spectrum[b] *= b >= bottom ? (b - bottom) / (top - bottom) * 0.99683774 + 0.0031622776 : 0.0031622776;
    }
    if (request.stretched_noise) shaped_noise(spectrum);
}

// FUN_18016e830, stretched consonants: the spectrum's envelope (mean magnitude over 20-bin boxes) imposed on a window
// of the engine's noise buffer taken at the current time, so held frames do not repeat.
void Synthesizer::shaped_noise(Spectrum& spectrum) {
    std::vector<double> x, y;
    for (int c = 10;; c += 20) {
        int from = std::max(0, c - 20), to = std::min(c, Bins);
        double sum = 0;
        for (int b = from; b < to; b++) sum += std::abs(spectrum[b]);
        x.push_back((c - 10) / (Bins - 1.0));
        y.push_back(to > from ? sum / (to - from) : 0);
        if (c + 10 >= Bins) break;
    }
    x.push_back(1);
    y.push_back(y.back());
    int centre = static_cast<int>(static_cast<uint32_t>(static_cast<int>(time_ * SampleRate + 0.5)) % 0x204cd + 0xac44);
    Spectrum xs = analyse(std::span<const float>(noise()).subspan(centre - N / 2, N + 1));
    double scale = 1 / (std::pow(10, -1.5) * 32768);
    for (int b = 0; b < Bins; b++) {
        double env = Epr::interpolate(x, y, b / (Bins - 1.0));
        spectrum[b] = b == 0 || b == Bins - 1 ? std::complex<double>(env * scale * xs[2 * b].real(), 0) : xs[2 * b] * (env * scale);
    }
}

const Frame& Synthesizer::frame(const Part& part, int k) {
    int64_t offset = part.frames[std::clamp(k, 0, part.frame_count() - 1)];
    auto [entry, added] = frames_.try_emplace(offset);
    if (added) {
        Frame& loaded = entry->second = ddb_.read_frame(offset);
        if (!loaded.freq.empty() && loaded.f0_cents > NoPitch) {
            double f0 = loaded.f0_hz();
            for (size_t i = 0; i < loaded.freq.size(); i++)
                if (loaded.freq[i] > 0) loaded.freq[i] = static_cast<float>((i + 1) * f0);
        }
    }
    return entry->second;
}

// FUN_1801492b0: 2049 samples around PCM sample 1024 + 256 k, Blackman-Harris, zero-phase 4096-point FFT.
Synthesizer::Spectrum Synthesizer::source_spectrum(const Part& part, int k) {
    ddb_.read_pcm(part, Hop * k, pcm_);
    return analyse(pcm_);
}

Synthesizer::Spectrum Synthesizer::analyse(std::span<const float> pcm) {
    const auto& window = analysis_window();
    std::fill(source_buffer_.begin(), source_buffer_.end(), 0.0);
    int half = N / 2;
    for (int j = 0; j < half; j++) source_buffer_[j] = pcm[half + j] * window[half + j];
    for (int j = 1; j <= half; j++) source_buffer_[SourceN - j] = pcm[half - j] * window[half - j];
    Spectrum spectrum(SourceBins);
    source_fft_.forward(source_buffer_, spectrum);
    return spectrum;
}

std::vector<double> Synthesizer::inverse(Spectrum& spectrum) {
    std::vector<double> samples(N);
    output_fft_.inverse(spectrum, samples);
    for (auto& sample : samples) sample *= N;
    return samples;
}

}
