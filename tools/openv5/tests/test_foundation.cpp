#include <cmath>
#include <complex>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>

#include "check.hpp"
#include "openv5/fft.hpp"
#include "openv5/json.hpp"

using namespace openv5;

namespace {

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

std::unique_ptr<json::Document> parse(const std::string& text) { return json::Document::parse(text); }

void test_json() {
    auto doc = parse(R"({"a":1,"b":[true,false,null,"x\n\"\\\/é😀"],"c":{"d":-2.5e3},"a":7,"e":""})");
    auto root = doc->root();
    CHECK(root.kind() == json::Kind::Object);
    CHECK(root.object_length() == 5);
    CHECK(root.get_property("a").get_int32() == 7);
    auto b = root.get_property("b");
    CHECK(b.array_length() == 4);
    CHECK(b[0].get_boolean() && !b[1].get_boolean() && b[2].kind() == json::Kind::Null);
    CHECK(b[3].get_string() == "x\n\"\\/\xc3\xa9\xf0\x9f\x98\x80");
    CHECK(root.get_property("c").get_property("d").get_double() == -2500.0);
    CHECK(root.get_property("c").get_property("d").get_single() == -2500.0f);
    CHECK(root.get_property("e").get_string().empty());
    json::Value missing;
    CHECK(!root.try_get_property("zzz", missing));
    CHECK(throws([&] { root.get_property("zzz"); }));
    CHECK(throws([&] { b.get_property("a"); }));
    CHECK(throws([&] { b[4]; }));

    size_t count = 0;
    std::string names;
    for (auto m : root.enumerate_object()) {
        names += std::string(m.name);
        count++;
    }
    CHECK(count == 5 && names == "abcae");
    int sum = 0;
    auto nums = parse(" [ 1 , 2,3 ,\n4 ] ");
    for (auto v : nums->root().enumerate_array()) sum += v.get_int32();
    CHECK(sum == 10);
    CHECK(parse("[]")->root().array_length() == 0);
    CHECK(parse("{}")->root().object_length() == 0);
    CHECK(parse("3.14159")->root().get_single() == 3.14159f);
    CHECK(parse("9007199254740993")->root().get_int64() == 9007199254740993LL);
    CHECK(parse("true")->root().kind() == json::Kind::True);
    CHECK(throws([] { parse("{\"a\":}"); }));
    CHECK(throws([] { parse("[1,2"); }));
    CHECK(throws([] { parse("\"abc"); }));
    CHECK(throws([] { parse("[1] x"); }));
    CHECK(throws([] { parse("{\"a\":1,}"); }));
    CHECK(throws([] { parse(""); }));
    CHECK(throws([] { parse("[1]")->root().get_property("a"); }));
    CHECK(throws([] { parse("\"s\"")->root().get_int32(); }));
    CHECK(throws([] { parse("1.5")->root().get_int32(); }));
}

void test_fft() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-1, 1);
    for (int n : {4, 8, 512, 1024}) {
        RealFourierTransform fft(n);
        std::vector<double> x(n), back(n);
        for (auto& v : x) v = dist(rng);
        std::vector<std::complex<double>> spec(n / 2 + 1);
        fft.forward(x, spec);
        double worst = 0;
        for (int k = 0; k <= n / 2; k++) {
            std::complex<double> sum = 0;
            for (int i = 0; i < n; i++) sum += x[i] * std::polar(1.0, -2.0 * M_PI * ((long long)k * i % n) / n);
            worst = std::max(worst, std::abs(sum - spec[k]));
        }
        CHECK_MSG(worst < 1e-9, "forward n=" + std::to_string(n) + " error " + std::to_string(worst));
        fft.inverse(spec, back);
        double round_trip = 0;
        for (int i = 0; i < n; i++) round_trip = std::max(round_trip, std::abs(back[i] - x[i]));
        CHECK_MSG(round_trip < 1e-12, "inverse n=" + std::to_string(n) + " error " + std::to_string(round_trip));
    }
}

}

int main() {
    test_json();
    test_fft();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
