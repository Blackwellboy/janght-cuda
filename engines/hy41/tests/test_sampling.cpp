// CPU check that drafted sampling follows the same distribution as plain sampling
#include "hy41_sampling.h"

#include <cstdio>

using namespace hy41;

static constexpr int V = 12, N = 2000000;

// Total variation distance between the counts and p
static double distance(const std::vector<double>& count, const std::vector<float>& p) {
    double d = 0.0;
    for (int i = 0; i < V; ++i) d += std::fabs(count[i] / N - p[i]);
    return 0.5 * d;
}

// A spread of scores, in a different order from the token IDs. Work out
// the smallest prefix covering top_p independently of the sampler.
static bool check_top_p(float top_p, int top_k = -1) {
    constexpr int n = 1024;
    auto id = [](int rank) { return (rank * 37) % n; };
    std::vector<float> logits(n), probs(n);
    std::vector<double> weight(n);
    for (int i = 0; i < n; ++i) {
        logits[id(i)] = -0.005f * i;
        weight[i] = std::exp(logits[id(i)] / 0.9);
    }
    const double total = std::accumulate(weight.begin(), weight.end(), 0.0);
    int count = 0;
    double mass = 0;
    while (count < (top_k < 0 ? n : top_k) && mass < top_p * total) mass += weight[count++];

    sampling_probs(logits.data(), n, 0.9f, top_k, top_p, probs.data());
    int kept = 0;
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        kept += probs[id(i)] > 0;
        if (std::fabs(probs[id(i)] - (i < count ? weight[i] / mass : 0.0)) > 1e-7) ok = false;
    }
    std::printf("top_p %g, top_k %d: %s  kept %d, expected %d\n", top_p, top_k, ok ? "PASS" : "FAIL", kept, count);
    return ok;
}

int main() {
    const float lp[V] = {2.0f, 1.5f, 1.0f, 0.8f, 0.5f, 0.0f, -0.3f, -0.5f, -1.0f, -1.5f, -2.0f, -4.0f};
    const float lq[V] = {0.5f, 2.2f, 0.1f, 1.8f, -1.0f, 0.7f, -0.3f, 0.5f, -2.0f, 0.5f, -1.0f, 1.0f};
    struct Case { const char* name; float temp; int top_k; float top_p; float q_top_p; };
    const Case cases[] = {{"no filter", 1.0f, -1, 1.0f, 1.0f}, {"temperature 0.6", 0.6f, -1, 1.0f, 1.0f},
                          {"top_p 0.8", 1.0f, -1, 0.8f, 0.8f}, {"top_k 4, drafter unfiltered", 1.0f, 4, 1.0f, 1.0f}};
    int fails = 0;
    for (float p : {0.5f, 0.95f, 0.99995f, 1.0f}) fails += !check_top_p(p);
    fails += !check_top_p(0.95f, 40);
    for (const Case& c : cases) {
        std::vector<float> p(V), q(V);
        sampling_probs(lp, V, c.temp, c.top_k, c.top_p, p.data());
        sampling_probs(lq, V, c.temp, -1, c.q_top_p, q.data());
        std::vector<double> plain(V, 0.0), spec(V, 0.0), old(V, 0.0);
        uint64_t rng = 42;
        for (int i = 0; i < N; ++i) {
            ++plain[draw_token(p.data(), V, rng)];
            const int32_t d = draw_token(q.data(), V, rng);
            int32_t t = 0;
            accept_draft(p.data(), q.data(), V, d, rng, t);
            ++spec[t];
            // What the engine did before: a refused draft is redrawn from p itself
            ++old[rand_u01(rng) <= std::min(1.0f, p[d] / q[d]) ? d : draw_token(p.data(), V, rng)];
        }
        const double a = distance(plain, p), b = distance(spec, p), o = distance(old, p);
        const bool ok = a < 0.002 && b < 0.002 && o > 0.02;
        fails += !ok;
        std::printf("%-30s %s  distance from p: plain %.4f, drafted %.4f, redraw from p %.4f\n", c.name, ok ? "PASS" : "FAIL", a, b, o);
    }
    std::vector<float> p(V);
    sampling_probs(lp, V, 1.0f, -1, 1.0f, p.data());
    uint64_t rng = 1;
    int refused = 0;
    for (int i = 0; i < 100000; ++i) {
        int32_t t = 0;
        refused += !accept_draft(p.data(), p.data(), V, draw_token(p.data(), V, rng), rng, t);
    }
    std::printf("%-30s %s  %d refused\n", "drafter equal to the model", refused ? "FAIL" : "PASS", refused);
    return fails || refused;
}
