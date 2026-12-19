#include "openv5/dvqm.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>

#include "openv5/ddb.hpp"
#include "openv5/epr.hpp"
#include "openv5/fft.hpp"
#include "openv5/schedule.hpp"
#include "openv5/synthesizer.hpp"
#include "openv5/util.hpp"

namespace openv5 {

namespace {

constexpr double Nyquist = 22050;
constexpr double Dt = Synthesizer::Hop / Synthesizer::SampleRate;
constexpr double Sr = Synthesizer::SampleRate;
constexpr int Hop = Synthesizer::Hop;

// .NET Math.Min / Math.Max: NaN when either argument is NaN, and -0 below +0.
double net_min(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return a < b || (a == b && std::signbit(a)) ? a : b;
}

double net_max(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return a > b || (a == b && !std::signbit(a)) ? a : b;
}

float net_max(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    return a > b || (a == b && !std::signbit(a)) ? a : b;
}

// .NET's seeded System.Random (Knuth's subtractive generator, Net5CompatSeedImpl), which the pulse phases draw from.
class NetRandom {
public:
    explicit NetRandom(int seed) {
        int subtraction = seed == std::numeric_limits<int>::min() ? std::numeric_limits<int>::max() : std::abs(seed);
        int mj = 161803398 - subtraction;
        seed_[55] = mj;
        int mk = 1;
        int ii = 0;
        for (int i = 1; i < 55; i++) {
            if ((ii += 21) >= 55) ii -= 55;
            seed_[ii] = mk;
            mk = mj - mk;
            if (mk < 0) mk += std::numeric_limits<int>::max();
            mj = seed_[ii];
        }
        for (int k = 1; k < 5; k++) {
            for (int i = 1; i < 56; i++) {
                int n = i + 30;
                if (n >= 55) n -= 55;
                seed_[i] -= seed_[1 + n];
                if (seed_[i] < 0) seed_[i] += std::numeric_limits<int>::max();
            }
        }
    }

    double next_double() { return sample() * (1.0 / std::numeric_limits<int>::max()); }

private:
    int sample() {
        if (++inext_ >= 56) inext_ = 1;
        if (++inextp_ >= 56) inextp_ = 1;
        int value = seed_[inext_] - seed_[inextp_];
        if (value == std::numeric_limits<int>::max()) value--;
        if (value < 0) value += std::numeric_limits<int>::max();
        seed_[inext_] = value;
        return value;
    }

    int seed_[56] = {};
    int inext_ = 0;
    int inextp_ = 21;
};

int binary_search(const std::vector<double>& x, double v) {
    int lo = 0, hi = static_cast<int>(x.size()) - 1;
    while (lo <= hi) {
        int i = lo + ((hi - lo) >> 1);
        if (x[i] == v) return i;
        if (x[i] < v) lo = i + 1;
        else hi = i - 1;
    }
    return ~lo;
}

double hz(double cents) { return cents <= NoPitch ? 0 : 440 * std::pow(2, cents / 1200); }

// DRS::splineComputeTimbreRegression's cepstral smoothing of a harmonic magnitude sequence (dB): log amplitudes
// mirrored to a power-of-two period, quefrencies above period x f0 / cutoff dropped over a 20 % taper.
std::vector<double> smooth(const std::vector<double>& db, double f0, double cutoff_hz) {
    int n = static_cast<int>(db.size()), half = 1;
    for (int v = n;; v >>= 1) {
        half *= 2;
        if (v <= 1) break;
    }
    int size = 2 * half;
    std::vector<double> x(size);
    for (int i = 0; i < n; i++) {
        double v = net_max(db[i], -150) * 0.11512926;
        x[i] = v;
        if (size - i < size) x[size - i] = v;
    }
    x[0] = x[std::min(1, n - 1)];
    for (int i = n; i <= size - n; i++) x[i] = x[n - 1];
    RealFourierTransform fft(size);
    std::vector<std::complex<double>> spectrum(size / 2 + 1);
    fft.forward(x, spectrum);
    double c = net_max(1, size * f0 / cutoff_hz);
    for (int b = 0; b < static_cast<int>(spectrum.size()); b++) {
        double d = b - c;
        if (d < 0) continue;
        spectrum[b] *= d >= c * 0.2 ? 0 : 1 - d / (c * 0.2);
    }
    std::vector<double> y(size);
    fft.inverse(spectrum, y);
    std::vector<double> result(n);
    for (int i = 0; i < n; i++) result[i] = y[i] / 0.11512926;
    return result;
}

// DRS::PSSM::DoDSESynthTimbreInterpolation's spectral envelope: the smoothing above at 15 kHz, then 10 passes
// that add the smoothed part of the magnitudes still above it with a growing step (0.5 + 0.075 i, at most 0.9).
std::vector<double> true_envelope(const std::vector<double>& db, double f0) {
    auto envelope = smooth(db, f0, 15000);
    std::vector<double> excess(db.size());
    for (int i = 1; i < 11; i++) {
        for (size_t k = 0; k < db.size(); k++) excess[k] = net_max(db[k] - envelope[k], 0);
        auto above = smooth(excess, f0, 15000);
        double step = net_min(0.5 + 0.075 * i, 0.9);
        for (size_t k = 0; k < envelope.size(); k++) envelope[k] += step * above[k];
    }
    return envelope;
}

struct Harmonics {
    std::vector<double> freq, amp, phase;
};

// Entry 0 of a frame's sinusoids sits at 0 Hz and is not a harmonic.
Harmonics harmonics(const Frame& f) {
    Harmonics h;
    if (f.freq.empty() || f.amp.empty()) return h;
    for (size_t k = 0; k < f.freq.size(); k++) {
        if (f.freq[k] <= 0 || f.freq[k] >= Nyquist || f.amp[k] >= Frame::EmptySlot) continue;
        h.freq.push_back(f.freq[k]);
        h.amp.push_back(f.amp[k]);
        h.phase.push_back(f.phase.empty() ? 0 : f.phase[k]);
    }
    return h;
}

}

DvqmTrack::DvqmTrack(std::span<const uint8_t> data, std::span<const DvqmBaselinePoint> baseline) {
    static constexpr uint8_t Tag[] = {'F', 'R', 'M', '2'};
    auto find = [&](size_t from) -> int64_t {
        auto found = std::search(data.begin() + from, data.end(), std::begin(Tag), std::end(Tag));
        return found == data.end() ? -1 : found - data.begin();
    };
    std::vector<Frame> frames;
    for (int64_t i = find(0); i >= 0;) {
        int32_t size = 0;
        if (static_cast<size_t>(i) + 8 <= data.size()) std::memcpy(&size, data.data() + i + 4, 4);
        if (size <= 0 || static_cast<size_t>(size) > data.size() - i) throw InvalidDataError("FRM2 frame runs past its wbhsm track.");
        frames.push_back(Frame::parse(data.subspan(i, size)));
        i = find(i + size);
    }
    std::sort(frames.begin(), frames.end(), [](const Frame& a, const Frame& b) { return a.time < b.time; });
    size_t n = frames.size();
    time.resize(n);
    f0_cents.resize(n);
    energy_db.resize(n);
    freq.resize(n);
    amp.resize(n);
    phase.resize(n);
    envelopes_.resize(n);
    for (size_t j = 0; j < n; j++) {
        time[j] = frames[j].time;
        f0_cents[j] = frames[j].f0_cents;
        auto h = harmonics(frames[j]);
        freq[j] = std::move(h.freq);
        amp[j] = std::move(h.amp);
        phase[j] = std::move(h.phase);
        energy_db[j] = sine_energy_db(freq[j], amp[j]);
    }
    // _wbhsm_CDVQMloadSample: baseline points within the track, in cents, held after the last one.
    for (const auto& p : baseline) {
        if (!(net_max(p.time, 0.0f) <= time.back() && p.hz > 0)) continue;
        baseline_time.push_back(net_max(p.time, 0.0f));
        baseline_cents.push_back(1200 * std::log2(p.hz / 440.0));
    }
}

// compute_sine_energy below 5 kHz, tapered over its top 5 %, in dB.
double DvqmTrack::sine_energy_db(const std::vector<double>& freq, const std::vector<double>& db) {
    constexpr double Limit = 5000;
    double energy = 0;
    for (size_t k = 0; k < freq.size(); k++) {
        if (freq[k] > Limit) break;
        double power = std::pow(10, db[k] / 10);
        energy += freq[k] <= Limit * 0.95 ? power : power * (Limit - freq[k]) / (Limit * 0.05);
    }
    return energy > 0 ? net_max(10 * std::log10(energy), Silent) : Silent;
}

DvqmTrack::Position DvqmTrack::at(double t) const {
    int n = static_cast<int>(time.size());
    if (t <= time[0]) return {0, 0, 0};
    if (t >= time.back()) return {n - 1, n - 1, 0};
    int i = binary_search(time, t);
    if (i >= 0) return {i, i, 0};
    i = ~i;
    return {i - 1, i, (t - time[i - 1]) / (time[i] - time[i - 1])};
}

int DvqmTrack::nearest(double t) const {
    auto [a, b, w] = at(t);
    return w < 0.5 ? a : b;
}

double DvqmTrack::f0_at(double t) const {
    auto [a, b, w] = at(t);
    double fa = f0_cents[a], fb = f0_cents[b];
    if (fa <= NoPitch) return fb;
    if (fb <= NoPitch) return fa;
    return fa + (fb - fa) * w;
}

const std::vector<double>& DvqmTrack::envelope(int j) const {
    std::lock_guard lock(mutex_);
    if (!envelopes_[j]) envelopes_[j] = true_envelope(amp[j], freq[j][0]);
    return *envelopes_[j];
}

// Harmonic m of pulse j is aperiodic when its phase, relative to what the fundamental's phase change predicts,
// moves by more than a quarter cycle to the next pulse (or from the previous one at the end).
bool DvqmTrack::aperiodic(int j, int m) const {
    int a = j + 1 < static_cast<int>(time.size()) ? j : j - 1, b = a + 1;
    if (a < 0 || m >= static_cast<int>(phase[a].size()) || m >= static_cast<int>(phase[b].size()) || phase[a].empty() || phase[b].empty())
        return false;
    double d = phase[b][m] - phase[a][m] - (m + 1) * (phase[b][0] - phase[a][0]);
    d -= round_even(d / (2 * M_PI)) * 2 * M_PI;
    return std::abs(d) > M_PI / 2;
}

double DvqmTrack::baseline_at(double t) const { return Epr::interpolate(baseline_time, baseline_cents, t); }

// The frame's harmonic magnitude at f relative to its sine energy: its spectral shape.
double DvqmTrack::shape_at(int j, double f) const { return freq[j].empty() ? 0 : Epr::interpolate(freq[j], amp[j], f) - energy_db[j]; }

DvqmSample::DvqmSample(std::string name, std::vector<float> config, int64_t track_offset, int track_size, std::vector<DvqmBaselinePoint> baseline)
    : name(std::move(name)), config(std::move(config)), track_offset_(track_offset), track_size_(track_size), baseline_(std::move(baseline)) {}

const DvqmTrack& DvqmSample::track(const DvqmLibrary& library) const {
    std::lock_guard lock(mutex_);
    if (!track_) track_ = std::make_unique<DvqmTrack>(library.read(track_offset_, track_size_), baseline_);
    return *track_;
}

DvqmEffect::DvqmEffect(const DvqmLibrary& library, bool attack, int id, std::vector<std::string> level_names, std::vector<std::string> keywords,
                       std::vector<float> config, std::vector<std::unique_ptr<DvqmSample>> samples, std::vector<std::vector<std::string>> phoneme_map)
    : library_(&library), attack_(attack), id_(id), level_names_(std::move(level_names)), keywords_(std::move(keywords)), config_(std::move(config)),
      samples_(std::move(samples)), phoneme_map_(std::move(phoneme_map)) {}

std::string DvqmEffect::name() const {
    std::string name;
    for (size_t i = 0; i < level_names_.size(); i++) name += (i ? " " : "") + level_names_[i];
    return name;
}

std::string DvqmEffect::icon() const { return keywords_.empty() ? std::string() : std::string(trim(keywords_[0])); }

std::optional<DvqmCategory> DvqmEffect::category() const {
    std::string_view c = keywords_.size() > 1 ? std::string_view(keywords_[1]) : std::string_view();
    if (c.find("pitch") != std::string_view::npos) return DvqmCategory::Pitch;
    if (c.find("dynamic") != std::string_view::npos) return DvqmCategory::Dynamic;
    if (c.find("tone") != std::string_view::npos) return DvqmCategory::Tone;
    if (c.find("ornamentation") != std::string_view::npos) return DvqmCategory::Ornamentation;
    return std::nullopt;
}

bool DvqmEffect::has_vibrato() const {
    return std::any_of(keywords_.begin(), keywords_.end(), [](const std::string& k) {
        std::string lower = k;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; });
        return lower.find("vibrato") != std::string::npos;
    });
}

bool DvqmEffect::can_speed_control() const { return static_cast<int>(config_[DvqmSample::IgnoreDurationCtrl] + 0.5) == 0; }

std::vector<std::string> DvqmEffect::sample_names() const {
    std::vector<std::string> names;
    for (const auto& s : samples_) names.push_back(s->name);
    return names;
}

// _wbhsm_CDVQMloadSample: the sample named like the phoneme, else the first phoneme-map row listing it,
// else the unnamed sample, "multiph", "F0".
const DvqmSample* DvqmEffect::sample_for(std::string_view phoneme) const {
    auto named = [&](std::string_view name) -> const DvqmSample* {
        for (const auto& s : samples_)
            if (s->name == name) return s.get();
        return nullptr;
    };
    if (auto found = named(phoneme)) return found;
    for (const auto& row : phoneme_map_) {
        if (row.empty() || std::find(row.begin() + 1, row.end(), phoneme) == row.end()) continue;
        if (auto mapped = named(row[0])) return mapped;
    }
    if (auto s = named("")) return s;
    if (auto s = named("multiph")) return s;
    return named("F0");
}

struct DvqmLibrary::Node {
    std::string id, name;
    int64_t offset = 0;
    int size = 0;
    std::vector<Node> children;
    std::optional<std::string> text;
    std::optional<std::vector<float>> floats;
    std::optional<std::vector<std::vector<std::string>>> rows;
    std::optional<std::vector<DvqmBaselinePoint>> baseline;

    const Node* child(std::string_view child_name) const {
        for (const auto& c : children)
            if (c.name == child_name) return &c;
        return nullptr;
    }
};

// CChunk / CChunkArray::Read in the flat (non-tree) layout: id, size, then for arrays the separate-file and lazy
// flags, the class's own fields, a child count and per child its name before the child chunk.
class DvqmLibrary::Reader {
public:
    Reader(const MappedFile& file, int64_t pos) : file_(file), pos_(pos) {}

    Node chunk(std::string name) {
        Node node;
        node.name = std::move(name);
        node.offset = pos_;
        node.id = tag();
        node.size = i32();
        int64_t end = node.offset + node.size;
        if (node.id == "DVQM" || node.id == "DPLA" || node.id == "DSAM") {
            array(node, end, [&] { i32(); });
        } else if (node.id == "DLAB") {
            array(node, end, [&] {
                if ((i32() & 1) != 0) i32();
            });
        } else if (node.id == "DKEY") {
            if ((i32() & 1) != 0) node.text = string();
        } else if (node.id == "DCFG") {
            if ((i32() & 1) != 0) {
                std::vector<float> floats(count());
                for (auto& f : floats) f = f32();
                node.floats = std::move(floats);
            }
        } else if (node.id == "DPHM") {
            if ((i32() & 1) != 0) {
                std::vector<std::vector<std::string>> rows(count());
                for (auto& row : rows) {
                    row.resize(count());
                    for (auto& s : row) s = string();
                }
                node.rows = std::move(rows);
            }
        } else if (node.id == "DBLN") {
            if ((i32() & 1) != 0) {
                std::vector<DvqmBaselinePoint> points(count());
                for (auto& p : points) {
                    float t = f32();
                    f32();
                    p = {t, f32()};
                }
                node.baseline = std::move(points);
            }
        }
        pos_ = end;
        return node;
    }

private:
    template <class Self>
    void array(Node& node, int64_t end, Self self) {
        i32();
        i32();
        self();
        int n = i32();
        for (int i = 0; i < n && pos_ < end; i++) {
            std::string name = string();
            node.children.push_back(chunk(std::move(name)));
        }
    }

    std::string tag() {
        auto b = file_.bytes(pos_, 4);
        pos_ += 4;
        return {b.begin(), b.end()};
    }

    std::string string() {
        int n = i32();
        if (n < 1) return {};
        auto b = file_.bytes(pos_, n);
        pos_ += n;
        return {b.begin(), b.end()};
    }

    int count() {
        int n = i32();
        if (n < 0) throw InvalidDataError("Negative count in a DVQM chunk.");
        return n;
    }

    int32_t i32() {
        int32_t v;
        std::memcpy(&v, file_.bytes(pos_, 4).data(), 4);
        pos_ += 4;
        return v;
    }

    float f32() {
        float v;
        std::memcpy(&v, file_.bytes(pos_, 4).data(), 4);
        pos_ += 4;
        return v;
    }

    const MappedFile& file_;
    int64_t pos_;
};

DvqmLibrary::DvqmLibrary(const std::filesystem::path& path) : path_(path), file_(path) {
    auto root = Reader(file_, 0).chunk("");
    if (root.id != "DVQM") throw InvalidDataError(utf8(path) + " is not a DVQM library.");
    attacks_ = table(root.child("attack"), true);
    releases_ = table(root.child("release"), false);
}

std::string DvqmLibrary::comp_id() const { return utf8(path_.parent_path().filename()); }

const DvqmEffect* DvqmLibrary::find(bool attack, std::span<const std::string> level_names) const {
    for (const auto& e : attack ? attacks_ : releases_)
        if (std::equal(e.level_names().begin(), e.level_names().end(), level_names.begin(), level_names.end())) return &e;
    return nullptr;
}

// DRS::Server::getCDVQMTableLabels: a placement's table lists, depth first and children before their parent,
// every label that holds samples; the entry index is the effect's NameID.
std::vector<DvqmEffect> DvqmLibrary::table(const Node* placement, bool attack) const {
    std::vector<DvqmEffect> result;
    if (!placement) return result;
    std::function<void(const Node&, const std::vector<std::string>&)> visit = [&](const Node& label, const std::vector<std::string>& path) {
        for (const auto& child : label.children) {
            if (child.id != "DLAB") continue;
            auto child_path = path;
            child_path.push_back(child.name);
            visit(child, child_path);
        }
        std::vector<std::unique_ptr<DvqmSample>> samples;
        for (const auto& node : label.children) {
            if (node.id != "DSAM") continue;
            const Node* track = node.child("wbhsm");
            if (!track) throw InvalidDataError("Sample " + node.name + " has no wbhsm track.");
            const Node* config = node.child("config");
            if (!config || !config->floats) throw InvalidDataError("Sample " + node.name + " has no config.");
            const Node* baseline = node.child("baseline");
            samples.push_back(std::make_unique<DvqmSample>(node.name, *config->floats, track->offset, track->size,
                                                           baseline && baseline->baseline ? *baseline->baseline : std::vector<DvqmBaselinePoint>()));
        }
        if (samples.empty()) return;
        std::vector<std::string> keywords;
        const Node* keyword_node = label.child("keywords");
        if (keyword_node && keyword_node->text)
            for (auto k : split(*keyword_node->text, ',', true)) keywords.emplace_back(k);
        const Node* config = label.child("config");
        if (!config || !config->floats) throw InvalidDataError("Effect " + label.name + " has no config.");
        const Node* phmap = label.child("phmap");
        result.emplace_back(*this, attack, static_cast<int>(result.size()), path, std::move(keywords), *config->floats, std::move(samples),
                            phmap && phmap->rows ? *phmap->rows : std::vector<std::vector<std::string>>());
    };
    for (const auto& label : placement->children)
        if (label.id == "DLAB") visit(label, {label.name});
    return result;
}

void DvqmFrame::apply(std::vector<double>& freq, std::vector<double>& amp) const {
    for (size_t i = 0; i < freq.size(); i++) {
        if (freq[i] <= 0 || amp[i] == Frame::EmptySlot) continue;
        double g = net_min(freq[i] / GridStep, GridCount - 1);
        int k = std::min(static_cast<int>(g), GridCount - 2);
        amp[i] += db[k] + (db[k + 1] - db[k]) * (g - k);
    }
}

namespace {

// T_WBHSM_DVQMCtrlShape with DRS::getCtrlShapeVal: rises to top over [0, lh] and falls over [rh, 1], with the
// curvature of each side set by lv / rv (0.5 linear).
struct CtrlShape {
    double lh, lv, rh, rv, top;

    double value(double x) const {
        x = std::clamp(x, 0.0, 1.0);
        double v = top;
        double l = x / lh;
        if (l < 1) v *= std::pow(l, exponent(lv));
        double r = (1 - x) / (1 - rh);
        if (r < 1) v *= std::pow(r, exponent(rv));
        return v;
    }

    static double exponent(double curve) {
        double c = (curve - 0.5) * -16;
        return c < 0 ? 1 / (1 - c) : c + 1;
    }
};

// _wbhsm_setconfig: the piecewise linear map from the effect region (seconds from its first frame) to sample
// time, through the sample's btime / onset / sustain / etime marks quantised to the frame grid. An attack starts
// at btime, a release ends at etime; the part between btime and sustain (an attack) or onset and etime (a
// release) runs at the speed's rate, the rest is stretched or cut to fit the region.
class TimeMap {
public:
    double b, e, total, duration;
    bool ignore;
    double start, end;

    TimeMap(bool attack, const std::vector<float>& cfg, double region, double rate, bool ignore_duration, double track_end) {
        auto q = [](double t) { return std::floor(t * Synthesizer::SampleRate / Hop + 0.5) * Hop / Synthesizer::SampleRate; };
        b = q(cfg[DvqmSample::BTime]);
        double o = q(cfg[DvqmSample::Onset]), s = q(cfg[DvqmSample::Sustain]);
        e = q(cfg[DvqmSample::ETime]);
        ignore = ignore_duration;
        double pre = o - b, mid = s - o, post = e - s;
        total = e - b;
        bool shaped = pre + post > 0;
        double c0 = !shaped ? 0.01 : attack ? pre / (pre + mid) : post / (post + mid);
        double c1 = !shaped ? 0.99 : attack ? (pre + mid) / total : (post + mid) / total;
        double d = ignore ? net_min(total, region) : region;
        duration = d;
        double r = rate;
        if (attack) {
            start = 0;
            end = d;
            auto inner = [&](double length) {
                if (c1 >= 0.999) return;
                points_.push_back({length, b + length / r});
                points_.push_back({length * c0, b + length / r * c0});
            };
            points_.push_back({0, b});
            double a = c1 * r * total;
            if (total * r <= d) {
                points_.push_back({d, e});
                inner(c1 * total * r);
            } else if (ignore && d < a) {
                points_.push_back({d, b + a});
                points_.push_back({c0 * d, b + c1 * c0 * r * total});
            } else if (a <= d) {
                points_.push_back({d, b + net_min(total, c1 * total + (d - a))});
                inner(c1 * d);
            } else {
                points_.push_back({d, b + d / r});
                if (d > a * c0) points_.push_back({c0 * d, b + c0 * d / r});
            }
        } else {
            double fraction = ignore && total <= region ? total / region : 1;
            start = (1 - fraction) * region;
            end = region;
            auto inner = [&](double length) {
                if (c1 >= 0.999) return;
                points_.push_back({end - length, e - length / r});
                points_.push_back({end - length * c0, e - length / r * c0});
            };
            points_.push_back({end, e});
            double a = c1 * r * total;
            if (total * r <= d) {
                points_.push_back({start, b});
                if (ignore) points_.push_back({end - c0 * d, e - total * c0});
                inner(c1 * total * r);
            } else if (ignore && a > d) {
                points_.push_back({start, e - a});
                points_.push_back({end - c0 * d, e - c1 * c0 * r * total});
            } else if (a <= d) {
                points_.push_back({start, e - net_min(total, c1 * total + (d - a))});
                inner(c1 * d);
            } else {
                points_.push_back({start, e - d / r});
                if (d > c0 * a) points_.push_back({end - c0 * d, e - c0 * d / r});
            }
        }
        points_.push_back({end + track_end - e + 1, track_end + 1});
        // List<T>.Sort: IntroSort orders three items with a swap network, which can reorder equal keys; fewer than
        // three or up to 16 more are insertion-sorted, which keeps them.
        auto by_u = [](const Point& p, const Point& q) { return p.u < q.u; };
        if (points_.size() == 3) {
            auto swap_if_greater = [&](int i, int j) {
                if (points_[i].u > points_[j].u) std::swap(points_[i], points_[j]);
            };
            swap_if_greater(0, 1);
            swap_if_greater(0, 2);
            swap_if_greater(1, 2);
        } else {
            std::stable_sort(points_.begin(), points_.end(), by_u);
        }
    }

    double position(double u) const { return (u - start) / (end - start); }

    // _wbhsm_getTimeMap: offsets of the map's last points from its first; key(2) is the sustain point.
    double key(int i) const {
        int at = static_cast<int>(points_.size()) - 1 - 4 + i;
        return at >= 0 ? points_[at].u - points_[0].u : 0;
    }

    double sample(double u) const {
        if (u <= points_[0].u) return points_[0].t;
        for (size_t i = 1; i < points_.size(); i++) {
            if (u > points_[i].u) continue;
            auto [u0, t0] = points_[i - 1];
            auto [u1, t1] = points_[i];
            return u1 == u0 ? t1 : t0 + (t1 - t0) * (u - u0) / (u1 - u0);
        }
        return points_.back().t;
    }

private:
    struct Point {
        double u, t;
    };

    std::vector<Point> points_;
};

CtrlShape shape(const std::vector<float>& cfg, int at, double top_factor, double scale) {
    return {cfg[at] / 100, cfg[at + 1] / 100, cfg[at + 2] / 100, cfg[at + 3] / 100,
            std::clamp(cfg[at + 4] / 100 * 2 * top_factor, 0.0, 1.0) * scale};
}

// _wbhsm_setconfig: the nominal f0, pulled toward the mean f0 near the region's end by shrunkF0Correction.
double reference_f0(const std::vector<float>& cfg, const DvqmTrack& track, const TimeMap& map, bool attack) {
    double reference = cfg[DvqmSample::F0];
    double shrunk = std::clamp(static_cast<double>(cfg[DvqmSample::ShrunkF0Correction]), 0.0, 1.0);
    if (shrunk <= 0 || (map.ignore && map.total > map.duration)) return reference;
    double q = attack ? (map.sample(map.end) - map.b) / map.total : (map.e - map.sample(map.start)) / map.total;
    if (q >= 1) return reference;
    double lo = attack ? map.b + map.total * 0.75 * q : map.e - map.total * q;
    double hi = attack ? map.b + map.total * q : map.e - map.total * 0.75 * q;
    double sum = 0, count = 0;
    for (size_t j = 0; j < track.time.size(); j++) {
        if (track.time[j] < lo || track.time[j] > hi || track.f0_cents[j] <= -10000) continue;
        sum += std::abs(track.f0_cents[j] - reference) < 100 ? track.f0_cents[j] : reference;
        count++;
    }
    return count > 0 ? reference + (sum / count - reference) * shrunk : reference;
}

void shift(FrameRequest& r, double cents, DvqmVoiceFrame state, double w) {
    if (!r.dvqm) r.dvqm = std::make_shared<DvqmFrame>();
    if (r.pitch_cents > NoPitch) {
        r.pitch_cents += w * cents;
        r.dvqm->cents += w * cents;
    }
    r.dvqm->voices.push_back(std::move(state));
}

// renderDVQM: with fadeHPF the voice's harmonics below 1 kHz drop by up to 25 dB, and all rise 6 dB, as it
// fades into an attack or out of a release (fadeMode 0 follows the fade, otherwise full).
void fade_hpf(DvqmFrame& frame, const std::vector<float>& cfg, double fade) {
    if (cfg[DvqmSample::FadeHpf] < 0.5) return;
    double w = cfg[DvqmSample::FadeMode] < 0.5 ? fade : 1;
    for (int g = 0; g < DvqmFrame::GridCount; g++) {
        double f = g * DvqmFrame::GridStep;
        frame.db[g] += 6 * w - (f < 1000 ? 25 * w * (1000 - f) / 1000 : 0);
    }
}

const std::string* anchor(const DdiFile& ddi, const std::vector<std::string>& phonemes) {
    for (const auto& p : phonemes)
        if (ddi.in_group("Vowels", p) && ddi.stationary.contains(p)) return &p;
    for (const auto& p : phonemes)
        if (ddi.stationary.contains(p)) return &p;
    return nullptr;
}

bool place(const DdiFile& ddi, const ScheduledNote& note, const DvqmNoteEffect& setting, std::span<FrameRequest> requests, int index) {
    const std::string* anchored = anchor(ddi, note.phonemes);
    if (!anchored) return false;
    const std::string& vowel = *anchored;
    int frame_count = static_cast<int>(requests.size());
    int note_start = note.start, note_length = note.length;
    int note_end = std::min(note_start + note_length, frame_count);
    int vs = -1;
    for (int f = std::max(note_start, 0); f < note_end; f++) {
        if (requests[f].phoneme == vowel) {
            vs = f;
            break;
        }
    }
    if (vs < 0) return false;
    int ve = vs + 1;
    while (ve < note_end && requests[ve].phoneme == vowel) ve++;
    auto silence = [&](int f) { return requests[f].part != nullptr && ddi.in_group("Silence", requests[f].phoneme); };

    // setDVQMPitch creates no DVQM for a top factor of 0.
    if (setting.top_factor <= 0) return false;
    const DvqmEffect& effect = *setting.effect;
    // The editor draws an attack over at most the note's first half and a release over at most its second
    // (UIEmotionNote.IsHit); the engine's region is the vowel up to the next phoneme.
    int half = note_start + note_length / 2;
    int start = effect.is_attack() ? vs : std::max(vs, half);
    int end = effect.is_attack() ? std::min(ve, std::max(half, vs + 1)) : ve;
    if (end - start < 2) return false;

    const DvqmSample* sample = effect.sample_for(vowel);
    if (!sample) return false;
    const DvqmTrack& track = sample->track(effect.library());
    const std::vector<float>& cfg = sample->config;
    // setDVQMPitch: with muteVowelToSilenceArticulation an attack after silence starts at the silence-to-vowel
    // articulation, so the sample sings the onset in place of the voice.
    if (effect.is_attack() && cfg[DvqmSample::Mute] >= 0.5 && vs == start) {
        while (start > 0 && silence(start - 1)) start--;
    }
    bool force = cfg[DvqmSample::ForceFade] >= 0.5;
    double pitch = requests[vs].pitch_cents;
    // setDVQMPitch: tops scaled by 2 x the note's top factor; timbre, exc and reg fade out from 2400 to 3600 cents.
    double high = pitch > 3600 ? 0 : pitch > 2400 ? 1 - (pitch - 2400) / 1200 : 1;
    auto f0_shape = shape(cfg, DvqmSample::ShapeF0, setting.top_factor, 1);
    auto reg_shape = shape(cfg, DvqmSample::ShapeReg, setting.top_factor, high);
    auto exc_shape = shape(cfg, DvqmSample::ShapeExc, setting.top_factor, high);
    auto timbre_shape = shape(cfg, DvqmSample::ShapeTimbre, setting.top_factor, high);

    bool ignore = cfg[DvqmSample::IgnoreDurationCtrl] >= 0.5;
    // The score note carries speed / 100 (0.5 when unset) to setconfig (createDaisyScoreNote).
    double speed = setting.speed / 100.0;
    double rate = ignore ? 1 : speed < 0.5 ? speed * 1.5 + 0.25 : speed * 2;
    TimeMap map(effect.is_attack(), cfg, (end - start) * Dt, rate, ignore, track.time.back());
    double reference = reference_f0(cfg, track, map, effect.is_attack());
    double vibrato_from = map.sample(map.start);

    // computeSampleF0: a sample with a baseline follows the baseline through the time map but reads its vibrato
    // around it at the voice's own pace from where the region starts.
    auto sample_f0 = [&](double u) {
        double tau = map.sample(u);
        if (track.baseline_time.empty()) return track.f0_at(tau);
        double tv = vibrato_from + (u - map.start);
        double f = track.f0_at(tv);
        return f <= NoPitch ? f : track.baseline_at(tau) + f - track.baseline_at(tv);
    };
    auto pitch_delta = [&](double u) {
        double s = sample_f0(u);
        return s <= NoPitch ? 0 : f0_shape.value(map.position(u)) * (s - reference);
    };

    auto voice = std::make_shared<DvqmVoice>();
    voice->index = index;
    voice->attack = effect.is_attack();
    voice->track = &track;
    voice->config = &cfg;
    voice->note_start = note_start;
    voice->note_end = note_end;
    voice->reg_top = reg_shape.top;
    voice->reg_lh = reg_shape.lh;
    voice->reg_rh = reg_shape.rh;
    voice->sustain_key = map.key(2);
    auto state = [&](double u, bool sounding, double fade) {
        double x = map.position(u);
        return DvqmVoiceFrame{voice, map.sample(u), exc_shape.value(x), timbre_shape.value(x), reg_shape.value(x), sounding, fade};
    };

    // Frame i of the region sits at i dt; the region's end, one frame after its last, is never reached.
    int first = start + static_cast<int>(std::ceil(map.start / Dt - 1e-9)), last = start + static_cast<int>(std::ceil(map.end / Dt - 1e-9)) - 1;
    voice->start = first;
    voice->end = last;
    for (int f = first; f <= last; f++) {
        double u = (f - start) * Dt;
        shift(requests[f], pitch_delta(u), state(u, true, -1), 1);
    }
    // getDVQMSynthPitchHz / renderDVQM: an attack fades in over advanceFadeIn frames before the note; a release
    // keeps sounding and fades out over delayFadeOut frames after the note.
    if (effect.is_attack()) {
        int frames = static_cast<int>(cfg[DvqmSample::AdvanceFadeIn]);
        double f0 = pitch_delta(map.start);
        // forceFadeBoundariesAtVowelsegment counts the fade from the region instead of the note.
        int from = (force ? first : std::min(note_start, first)) - frames;
        for (int f = std::max(from, 0); f < first && f < frame_count; f++) {
            double w = net_min(static_cast<double>(f - from) / frames, 1);
            shift(requests[f], f0, state(map.start, false, std::clamp(static_cast<double>(f - (first - frames)) / frames, 0.0, 1.0)), w);
            fade_hpf(*requests[f].dvqm, cfg, std::clamp(static_cast<double>(f - (first - frames)) / frames, 0.0, 1.0));
        }
    } else {
        int frames = static_cast<int>(cfg[DvqmSample::DelayFadeOut]);
        double f0 = pitch_delta(map.end);
        int stop = (force ? last + 1 : std::max(note_end, last + 1)) + frames;
        for (int f = last + 1; f < stop && f < frame_count; f++) {
            double w = net_min(static_cast<double>(stop - f) / frames, 1);
            double u = (f - start) * Dt;
            double fade = static_cast<double>(f - last) / (stop - last);
            shift(requests[f], f0, state(u, true, fade), w);
            fade_hpf(*requests[f].dvqm, cfg, 1 - fade);
        }
    }
    return true;
}

struct VoiceShape {
    double f0, level;
    std::vector<double> freq, envelope;
};

// Harmonic magnitudes of the rendered voice per frame (amplitude dB of a 2049-point Hann analysis).
class VoiceAnalysis {
public:
    explicit VoiceAnalysis(const std::vector<float>& voice) : voice_(voice), fft_(N), window_(N) {
        for (int i = 0; i < N; i++) window_[i] = 0.5 - 0.5 * std::cos(2 * M_PI * i / N);
    }

    std::optional<VoiceShape> harmonics(int frame, double f0) {
        std::vector<double> buffer(N);
        int c = frame * Hop;
        for (int i = 0; i < N; i++) {
            int n = c - N / 2 + i;
            buffer[i] = n >= 0 && n < static_cast<int>(voice_.size()) ? voice_[n] * window_[i] : 0;
        }
        std::vector<std::complex<double>> spectrum(N / 2 + 1);
        fft_.forward(buffer, spectrum);
        double scale = 2 / std::accumulate(window_.begin(), window_.end(), 0.0), bin = Sr / N;
        std::vector<double> freq, db;
        for (int h = 1; h * f0 < 0.95 * Sr / 2; h++) {
            int b0 = static_cast<int>(std::floor((h - 0.3) * f0 / bin)), b1 = static_cast<int>(std::ceil((h + 0.3) * f0 / bin));
            double peak = 0;
            for (int b = std::max(b0, 0); b <= std::min(b1, N / 2); b++) peak = net_max(peak, std::abs(spectrum[b]) * scale);
            freq.push_back(h * f0);
            db.push_back(peak > 0 ? net_max(20 * std::log10(peak), -200) : -200);
        }
        if (freq.empty()) return std::nullopt;
        double level = DvqmTrack::sine_energy_db(freq, db);
        if (level <= DvqmTrack::Silent) return std::nullopt;
        auto envelope = true_envelope(db, f0);
        return VoiceShape{f0, level, std::move(freq), std::move(envelope)};
    }

private:
    static constexpr int N = 2048;
    const std::vector<float>& voice_;
    RealFourierTransform fft_;
    std::vector<double> window_;
};

double smoothed_hz(const DvqmTrack& track, double tau) {
    double sum = 0;
    int count = 0;
    auto add = [&](int i) {
        double f = hz(track.f0_cents[i]);
        if (f <= 0) return;
        sum += f;
        count++;
    };
    for (int i = track.nearest(tau); i >= 0 && track.time[i] >= tau - 0.012; i--) add(i);
    for (int i = track.nearest(tau) + 1; i < static_cast<int>(track.time.size()) && track.time[i] <= tau + 0.012; i++) add(i);
    return count > 0 ? sum / count : 0;
}

void add_pulse(std::vector<double>& y, double at, double rise, double fall, double f0, const DvqmTrack& track, int j, double timbre, double level,
               const std::optional<VoiceShape>& voice, NetRandom& random) {
    const auto& freq = track.freq[j];
    double top = net_min(0.95 * Sr / 2, freq.back() + track.freq[j][0] / 2);
    int count = static_cast<int>(top / f0);
    if (count < 1) return;
    std::vector<double> db(count), hf(count);
    const auto& envelope = track.envelope(j);
    for (int h = 0; h < count; h++) {
        double f = (h + 1) * f0;
        hf[h] = f;
        db[h] = track.shape_at(j, f);
        if (!voice) continue;
        double own = Epr::interpolate(freq, envelope, f) - track.energy_db[j];
        double target = Epr::interpolate(voice->freq, voice->envelope, f) - voice->level;
        db[h] += (1 - timbre) * (target - own);
    }
    double norm = DvqmTrack::sine_energy_db(hf, db);
    int lo = static_cast<int>(std::ceil(at - rise)), hi = static_cast<int>(std::floor(at + fall));
    double fs0 = freq[0];
    int length = static_cast<int>(y.size());
    for (int h = 0; h < count; h++) {
        double a = std::pow(10, (db[h] - norm + level) / 20);
        int m = std::clamp(static_cast<int>(round_even(hf[h] / fs0)) - 1, 0, static_cast<int>(freq.size()) - 1);
        double phase = track.aperiodic(j, m) ? random.next_double() * 2 * M_PI : track.phase[j][m];
        double w0 = 2 * M_PI * hf[h] / Sr;
        double step_re = std::cos(w0), step_im = std::sin(w0);
        double angle = w0 * (lo - at) + phase;
        double z_re = a * std::cos(angle), z_im = a * std::sin(angle);
        for (int n = lo; n <= hi; n++) {
            if (n >= 0 && n < length) {
                double x = n - at;
                double w = x < 0 ? 0.5 + 0.5 * std::cos(M_PI * x / rise) : 0.5 + 0.5 * std::cos(M_PI * x / fall);
                y[n] += z_re * w;
            }
            double re = z_re * step_re - z_im * step_im;
            double im = z_im * step_re + z_re * step_im;
            z_re = re;
            z_im = im;
        }
    }
}

// The sample's own pulses, one per output period: each pulse is the nearest recorded pulse's harmonics with
// their recorded phases, its spectral envelope moved toward the voice's by the timbre shape, at the frame's level.
// Periods follow the voice's pitch with the recorded pulse-to-pulse period changes, so the sample's jitter and
// irregular pulses come through; harmonics whose phase does not carry over from pulse to pulse are noise and
// get a new phase in every pulse, so breath stays noise when pulses repeat.
std::vector<float> pulses(const DvqmTrack& track, const std::map<int, DvqmVoiceFrame>& states, int from, int to, const std::vector<double>& hz_at,
                          const std::vector<std::optional<VoiceShape>>& dse, const std::vector<double>& level) {
    int first = from * Hop - Hop, last = (to + 1) * Hop;
    std::vector<double> y(last - first);
    auto at = [&](auto value, double pos) {
        int k = std::clamp(static_cast<int>(std::floor(pos)), from, to), k1 = std::min(k + 1, to);
        double w = std::clamp(pos - k, 0.0, 1.0);
        return value(k) + (value(k1) - value(k)) * w;
    };
    double t = from * Hop, previous = 0;
    NetRandom random(from);
    while (t < last) {
        double pos = t / Hop;
        double target = at([&](int f) { return hz_at[f - from]; }, pos);
        if (target <= 0) {
            t += Hop;
            continue;
        }
        double tau = at([&](int f) { return states.at(f).tau; }, pos);
        int j = track.nearest(tau);
        double fs = hz(track.f0_cents[j]), smooth = smoothed_hz(track, tau);
        double f0 = target * (fs > 0 && smooth > 0 ? std::clamp(fs / smooth, 0.5, 2.0) : 1);
        double period = Sr / f0;
        if (previous <= 0) previous = period;
        int k = std::clamp(static_cast<int>(round_even(pos)), from, to);
        const auto& voice_shape = dse[k - from];
        double timbre = at([&](int f) { return states.at(f).timbre; }, pos), lvl = at([&](int f) { return level[f - from]; }, pos);
        if (!track.freq[j].empty()) add_pulse(y, t - first, previous, period, f0, track, j, timbre, lvl, voice_shape, random);
        previous = period;
        t += period;
    }
    return std::vector<float>(y.begin(), y.end());
}

void scale(std::vector<float>& y, int frame, double g) {
    for (int n = std::max(0, (frame - 1) * Hop); n < std::min(static_cast<int>(y.size()), (frame + 1) * Hop); n++) {
        double t = 1 - std::abs(n - frame * Hop) / static_cast<double>(Hop);
        y[n] = static_cast<float>(y[n] * (1 + (g - 1) * t));
    }
}

void mix_voice(std::span<const FrameRequest> requests, std::vector<float>& output, std::vector<float>& voice, VoiceAnalysis& analysis, const DvqmVoice* v,
               const std::vector<const DvqmVoice*>& all) {
    const DvqmTrack& track = *v->track;
    const std::vector<float>& cfg = *v->config;
    int count = static_cast<int>(requests.size());
    auto sung = [&](int f) { return requests[f].part != nullptr; };
    std::map<int, DvqmVoiceFrame> states;
    for (int f = 0; f < count; f++) {
        if (!requests[f].dvqm) continue;
        for (const auto& s : requests[f].dvqm->voices)
            if (s.voice.get() == v) states.insert_or_assign(f, s);
    }
    std::vector<int> sounding;
    for (const auto& [f, s] : states)
        if (s.sounding) sounding.push_back(f);
    if (sounding.empty()) return;
    int from = sounding.front(), to = sounding.back();
    auto synth_hz = [&](int f) {
        for (int d = 0; d < count; d++) {
            for (int g : {f - d, f + d}) {
                if (g >= from && g <= to && hz(requests[g].pitch_cents) > 0 && sung(g)) return hz(requests[g].pitch_cents);
            }
            if (f - d < from && f + d > to) break;
        }
        return 0.0;
    };
    std::vector<double> hz_at(to - from + 1);
    for (int f = from; f <= to; f++) hz_at[f - from] = synth_hz(f);
    if (std::all_of(hz_at.begin(), hz_at.end(), [](double h) { return h <= 0; })) return;
    std::vector<std::optional<VoiceShape>> dse(to - from + 1);
    for (int f = from; f <= to; f++)
        if (sung(f) && hz(requests[f].pitch_cents) > 0) dse[f - from] = analysis.harmonics(f, hz(requests[f].pitch_cents));
    auto sample_level = [&](int f, double at_hz) {
        int j = track.nearest(states.at(f).tau);
        double fs = hz(track.f0_cents[j]);
        return track.energy_db[j] + (fs > 0 && at_hz > 0 ? 6 * std::log2(at_hz / fs) : 0);
    };

    // _wbhsm_compute_gain_and_f0 (preserveDSEEnergy 3): the sample's level over the region, each pulse
    // transposed to the voice's pitch and weighted by its energy, is matched to the voice 15 frames (at most a
    // quarter of the region) in; the difference left at the region's other end is what the voice fades by.
    double gain = cfg[DvqmSample::GainDb];
    double fade = 0;
    if (static_cast<int>(cfg[29] + 0.5) == 3) {
        int reference = std::min(from + std::min(15, (to - from + 1) / 4), to);
        const auto& ref_frame = dse[reference - from];
        if (ref_frame) {
            double fr = ref_frame->f0;
            int a = track.nearest(states.at(from).tau), b = track.nearest(states.at(to).tau);
            double sum = 0, weight = 0;
            for (int j = std::min(a, b); j <= std::max(a, b); j++) {
                double fs = hz(track.f0_cents[j]);
                if (fs <= 0 || track.freq[j].size() < 1) continue;
                double e = std::pow(10, track.energy_db[j] / 10), w = e * fr / fs;
                sum += (track.energy_db[j] + 6 * std::log2(fr / fs)) * w;
                weight += w;
            }
            gain += std::clamp(ref_frame->level - (weight > 0 ? sum / weight : sum), -50.0, 50.0);
        }
        int other = v->attack ? from : to;
        const auto& other_frame = dse[other - from];
        if (other_frame) {
            double mismatch = std::clamp(other_frame->level - sample_level(other, other_frame->f0), -50.0, 50.0) - gain;
            bool keep = v->attack ? v->reg_lh <= 0 : v->reg_rh >= 1;
            fade = keep ? mismatch * v->reg_top : 0;
        }
    }

    // The level each frame is resynthesised at: the voice's, moved toward the sample's own by the reg shape.
    std::vector<double> level(to - from + 1);
    for (int f = from; f <= to; f++) {
        double s = sample_level(f, hz_at[f - from]) + gain;
        const auto& d = dse[f - from];
        level[f - from] = !d ? s : d->level + states.at(f).reg * (s - d->level);
    }
    auto sample = pulses(track, states, from, to, hz_at, dse, level);

    // renderDVQM: before an attack the voice moves toward the sample's level as 20 log10((10^(-g/20) - 1) sqrt(fade) + 1);
    // after a release it returns from it.
    for (const auto& [f, s] : states) {
        if (s.fade < 0 || fade == 0) continue;
        double db = v->attack ? 20 * std::log10((std::pow(10, -fade / 20) - 1) * std::sqrt(s.fade) + 1) : -fade * (1 - s.fade);
        scale(voice, f, std::pow(10, db / 20));
        scale(output, f, std::pow(10, db / 20));
    }

    // WriteOutputBuffer: output (1 - w) + w sample, w = min(2 exc, 1); renderDVQM fades a later effect in over its
    // overlap with an earlier one and an attack out in the 10 frames before a following release's sustain point.
    auto weight = [&](int f) {
        auto found = states.find(f);
        if (found == states.end() || !found->second.sounding) return 0.0;
        double m = found->second.exc;
        for (const DvqmVoice* o : all) {
            if (o == v) continue;
            double lo = std::max(v->start, o->start), hi = std::min(v->end, o->end);
            if (hi - lo <= 1.5) continue;
            if (o->index < v->index) {
                m *= std::clamp((f - v->start) / (hi - lo), 0.0, 1.0);
            } else if (v->attack && !o->attack) {
                double fade_end = o->start + o->sustain_key / Dt;
                m *= std::clamp((fade_end - f) / 10, 0.0, 1.0);
            }
        }
        return net_min(2 * m, 1);
    };
    int first = from * Hop - Hop, last = (to + 1) * Hop;
    for (int n = std::max(first, 0); n < std::min(last, static_cast<int>(output.size())); n++) {
        double pos = static_cast<double>(n) / Hop;
        int k = static_cast<int>(std::floor(pos));
        double w = weight(k) + (weight(k + 1) - weight(k)) * (pos - k);
        if (w <= 0) continue;
        output[n] = static_cast<float>(output[n] * (1 - w) + w * sample[n - first]);
    }
}

}

namespace dvqm {

void apply(const DdiFile& ddi, std::span<const ScheduledNote> notes, std::span<FrameRequest> requests) {
    int index = 0;
    for (const auto& note : notes) {
        if (note.attack && place(ddi, note, *note.attack, requests, index)) index++;
        if (note.release && place(ddi, note, *note.release, requests, index)) index++;
    }
}

void mix(std::span<const FrameRequest> requests, std::vector<float>& output) {
    std::vector<const DvqmVoice*> voices;
    for (const auto& r : requests) {
        if (!r.dvqm) continue;
        for (const auto& s : r.dvqm->voices)
            if (std::find(voices.begin(), voices.end(), s.voice.get()) == voices.end()) voices.push_back(s.voice.get());
    }
    std::stable_sort(voices.begin(), voices.end(), [](const DvqmVoice* a, const DvqmVoice* b) { return a->index < b->index; });
    if (voices.empty()) return;
    std::vector<float> voice = output;
    VoiceAnalysis analysis(voice);
    for (const DvqmVoice* v : voices) mix_voice(requests, output, voice, analysis, v, voices);
}

}

}
