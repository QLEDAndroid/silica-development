#include "openv5/ddb.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace openv5 {

namespace {

class FrameReader {
public:
    explicit FrameReader(std::span<const uint8_t> data) : data_(data) {}

    Frame read() {
        Frame frame;
        pos_ = 12;
        frame.time = f64();
        uint64_t flags = u64();
        auto bit = [&](int b) { return (flags & (1ull << b)) != 0; };
        bool quantized = bit(30);
        if (flags & 7) {
            int n = static_cast<int>(u32());
            if (n > 0) {
                if (bit(1)) {
                    if (quantized) {
                        need(n);
                        frame.freq.resize(n);
                        for (int i = 0; i < n; i++) frame.freq[i] = static_cast<float>(i) + data_[pos_ + i] / 255.0f * 2.0f;
                        pos_ += n;
                    } else {
                        frame.freq = floats(n);
                    }
                }
                if (bit(0)) {
                    if (quantized) {
                        need(n);
                        float range = bit(10) ? 200.0f : 100.0f;
                        frame.amp.resize(n);
                        for (int i = 0; i < n; i++) {
                            uint8_t b = data_[pos_ + i];
                            frame.amp[i] = b == 0xff ? Frame::EmptySlot : b / 254.0f * range - 100.0f;
                        }
                        pos_ += n;
                    } else {
                        frame.amp = floats(n);
                    }
                }
                if (bit(2)) {
                    if (quantized) {
                        need(n);
                        frame.phase.resize(n);
                        for (int i = 0; i < n; i++) frame.phase[i] = data_[pos_ + i] / 255.0f * 2.0f * 3.14159265358979323846f;
                        pos_ += n;
                    } else {
                        frame.phase = floats(n);
                    }
                }
            }
        }
        if (flags & 0x30) {
            size_t m = u32();
            bool q29 = bit(29);
            if (!bit(5)) {
                skip(4 * m);
            } else {
                if (bit(4)) skip(q29 ? m : 4 * m);
                skip(q29 ? m : 4 * m);
            }
        }
        if (bit(6)) {
            size_t k = u32();
            need(2 * k);
            frame.samples.resize(k);
            if (k) std::memcpy(frame.samples.data(), &data_[pos_], 2 * k);
            pos_ += 2 * k;
        }
        if (bit(9)) {
            float f0 = f32();
            frame.f0_cents = bit(31) ? f0 : f0 <= 0 ? NoPitch : static_cast<float>(std::log(f0 / 440.0) * 1200.0 / std::log(2.0));
        }
        for (int b : {20, 10, 11, 12})
            if (bit(b)) skip(4);
        if (bit(13)) {
            uint32_t mask = u32();
            for (int i = 0; i < 20; i++)
                if (mask & (1u << i)) skip(i == 10 || i == 11 ? 0xa0 : i == 12 || i == 13 ? 0x50 : 4);
            skip(1);
        }
        if (bit(35)) skip(0x34);
        if (bit(37)) frame.env37_points = envelope(nullptr, nullptr);
        if (bit(27)) skip(0x174 + 0x4c + 0x4c);
        if (bit(14)) skip(0x1c + 7);
        if (bit(32)) skip(4ull * u32());
        if (bit(33)) {
            size_t k = u32();
            skip(8 * k + 0x60 + 8);
        }
        if (bit(34)) skip(4ull * u32());
        if (bit(16)) skip(4ull * u32());
        if (bit(18)) skip(1);
        if (bit(19)) skip(4);
        if (bit(21)) frame.res0 = resonances(u32());
        if (bit(22)) {
            frame.has_excitation = true;
            frame.gain = f32();
            frame.depth = f32();
            frame.slope = f32();
            frame.res1 = resonances(u32());
        }
        if (bit(7)) envelope(&frame.env7_x, &frame.env7_y);
        if (bit(8)) envelope(nullptr, nullptr);
        if (bit(17)) envelope(nullptr, nullptr);
        if (bit(23)) envelope(&frame.residual_x, &frame.residual_y);
        return frame;
    }

private:
    int envelope(std::vector<double>* out_x, std::vector<double>* out_y) {
        size_t start = pos_;
        skip(4);
        size_t size = u32();
        uint32_t flags = u32();
        size_t bytes = u32();
        float lo = f32();
        float hi = f32();
        skip(4);
        need(bytes);
        const uint8_t* raw = data_.data() + pos_;
        pos_ = start + size;
        need(0);
        auto raw_u16 = [&](size_t offset) {
            uint16_t v;
            std::memcpy(&v, raw + offset, 2);
            return v;
        };
        auto raw_f32 = [&](size_t offset) {
            float v;
            std::memcpy(&v, raw + offset, 4);
            return v;
        };
        std::vector<double> x, y;
        int quant = flags & (1u << 21) ? 1 : flags & (1u << 22) ? 2 : 0;
        int n;
        if ((flags & 3) == 1) {
            if (bytes < (quant == 2 ? 2u : quant == 1 ? 1u : 4u)) throw InvalidDataError("FRM2 envelope is too short.");
            double v = quant == 2 ? (hi - lo) * raw_u16(0) / 65535.0 + lo : quant == 1 ? (hi - lo) * raw[0] / 255.0 + lo : raw_f32(0);
            x = {0.0, 1.0};
            y = {v, v};
            n = 1;
        } else if ((flags & ((1u << 23) | (1u << 16))) == 0) {
            n = static_cast<int>(bytes / 4);
            x.resize(n);
            y.resize(n);
            for (int i = 0; i < n; i++) {
                x[i] = n > 1 ? i / (n - 1.0) : 0;
                y[i] = raw_f32(4 * i);
            }
        } else {
            n = static_cast<int>(quant == 2 ? bytes / 4 : quant == 1 ? bytes / 3 : bytes / 8);
            x.resize(n);
            y.resize(n);
            for (int i = 0; i < n; i++) {
                if (quant == 0) {
                    x[i] = raw_f32(8 * i);
                    y[i] = raw_f32(8 * i + 4);
                } else {
                    x[i] = raw_u16(2 * i) / 65535.0;
                    y[i] = quant == 2 ? (hi - lo) * raw_u16(2 * n + 2 * i) / 65535.0 + lo : (hi - lo) * raw[2 * n + i] / 255.0 + lo;
                }
            }
        }
        if (out_x) *out_x = std::move(x);
        if (out_y) *out_y = std::move(y);
        return n;
    }

    std::vector<Resonance> resonances(size_t n) {
        need(24 * n);
        std::vector<Resonance> result(n);
        for (auto& r : result) {
            r.freq = f64();
            r.amp_db = f64();
            r.bandwidth = f64();
        }
        return result;
    }

    std::vector<float> floats(size_t n) {
        need(4 * n);
        std::vector<float> v(n);
        std::memcpy(v.data(), &data_[pos_], 4 * n);
        pos_ += 4 * n;
        return v;
    }

    void need(size_t count) const {
        if (pos_ > data_.size() || count > data_.size() - pos_) throw InvalidDataError("FRM2 frame ends inside a field.");
    }

    void skip(size_t count) {
        need(count);
        pos_ += count;
    }

    template <class T>
    T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, &data_[pos_], sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    uint32_t u32() { return get<uint32_t>(); }
    uint64_t u64() { return get<uint64_t>(); }
    float f32() { return get<float>(); }
    double f64() { return get<double>(); }

    std::span<const uint8_t> data_;
    size_t pos_ = 0;
};

}

Frame Frame::parse(std::span<const uint8_t> data) { return FrameReader(data).read(); }

void DdbFile::read_pcm(const Part& part, int start, std::span<float> dst) const {
    std::fill(dst.begin(), dst.end(), 0.0f);
    int64_t from = std::max(start, 0);
    int64_t to = std::min<int64_t>(static_cast<int64_t>(start) + static_cast<int64_t>(dst.size()), part.sample_count);
    if (to <= from) return;
    auto bytes = file_.bytes(part.pcm_offset + 2 * from, 2 * (to - from));
    for (int64_t i = 0; i < to - from; i++) {
        int16_t sample;
        std::memcpy(&sample, &bytes[2 * i], 2);
        dst[from - start + i] = sample;
    }
}

double DdbFile::mean_square(const Part& part, int start, int count) const {
    std::vector<float> buffer(count);
    read_pcm(part, start, buffer);
    double sum = 0;
    for (float v : buffer) sum += v / 32768.0 * (v / 32768.0);
    return sum / count;
}

Frame DdbFile::read_frame(int64_t offset) const {
    auto header = file_.bytes(offset, 8);
    uint32_t tag, size;
    std::memcpy(&tag, header.data(), 4);
    std::memcpy(&size, header.data() + 4, 4);
    if (tag != 0x324d5246) {
        char text[64];
        std::snprintf(text, sizeof text, "No FRM2 frame at 0x%llx.", static_cast<unsigned long long>(offset));
        throw InvalidDataError(text);
    }
    return Frame::parse(file_.bytes(offset, size));
}

}
