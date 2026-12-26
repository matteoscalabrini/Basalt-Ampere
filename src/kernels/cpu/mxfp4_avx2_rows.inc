// src/kernels/cpu/mxfp4_avx2_rows.inc - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes. Included by mxfp4_avx2.cpp (BASALT_MXFP4_VNNI 0) and mxfp4_avx2_vnni.cpp (BASALT_MXFP4_VNNI 1: vpdpbusd).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once for all NT tokens using unsigned weights
// shifted by +12 (kvalues_mxfp4 + 12 in [0..24]) paired with a precomputed -12 * sum(y) four-wise seed per token block,
// avoiding per-element sign flips. For multi-token calls (NT >= 2), even and odd blocks accumulate in separate passes
// so only half as many accumulators are live at once while preserving the exact two-accumulator FMA order of
// ggml_vec_dot_mxfp4_q8_0: same int32 sums per block, same d_y * e8m0_half scale, same (accum1, accum2) chains, and
// same final hsum8(accum1 + accum2).

namespace basalt::kernels::cpu {
namespace {

struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], duplicated across both 128-bit lanes for 256-bit vpshufb.
// For any y in [-128, 127], 2 * 24 * 128 = 6144 <= 32767 so vpmaddubsw never saturates.
alignas(32) constexpr uint8_t kValuesU8[32] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Low 128-bit lane extracts low nibbles (shift 0), high 128-bit lane extracts high nibbles (shift 4).
alignas(32) constexpr int32_t kNibbleShift[8] = {0, 0, 0, 0, 4, 4, 4, 4};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;
constexpr int kMaxHalfBlks = kMaxT * kMaxN / (2 * QK_MXFP4);
constexpr int kMaxFused2RowT = BASALT_MXFP4_VNNI ? 3 : 2;

// The pool streams the rows from DRAM, so each row asks for its bytes this far ahead of the decode (in bytes).
constexpr int kPrefetchAhead = 2048;
inline void row_ahead(const block_mxfp4* p) { _mm_prefetch((const char*) p + kPrefetchAhead, _MM_HINT_T0); }

// Pre-unpacked Q8_0 block (32 values) per token: quantized bytes and -12 * four-wise byte sums.
struct alignas(32) TokBlk {
    __m256i y;
    __m256i seed;
};

// Even blocks (2*ip) and odd blocks (2*ip + 1) sit in separate contiguous halves for sequential streaming.
struct alignas(32) TokBuf {
    TokBlk even[kMaxHalfBlks];
    TokBlk odd[kMaxHalfBlks];
    float d_even[kMaxHalfBlks];
    float d_odd[kMaxHalfBlks];
};

TokBuf* tok_buf() {
    alignas(32) static thread_local TokBuf buf;
    return &buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline __m256i decode_blk(const block_mxfp4* x, const __m256i values, const __m256i m4b, const __m256i nibble) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x->qs));
    return _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokBuf* tb) {
    const __m256i bias = _mm256_set1_epi8(12);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i neg_ones = _mm256_set1_epi16(-1);
#endif
    for (int ip = 0; ip < npairs; ++ip) {
        TokBlk* de = tb->even + (size_t) ip * NT;
        TokBlk* dod = tb->odd + (size_t) ip * NT;
        float* fe = tb->d_even + (size_t) ip * NT;
        float* fo = tb->d_odd + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs);
            de[t].y = q0;
            dod[t].y = q1;
#if BASALT_MXFP4_VNNI
            de[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q0));
            dod[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q1));
#else
            de[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q0), neg_ones);
            dod[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q1), neg_ones);
#endif
            fe[t] = h2f(y[t][2 * ip + 0].d);
            fo[t] = h2f(y[t][2 * ip + 1].d);
        }
    }
}

// Single-token (NT == 1): single sequential sweep over both blocks per pair, keeping all 2*R accumulators live.
template <int R>
inline void rows_dot_1tok(const block_mxfp4* const* w, int npairs, const TokBuf* tb, float (*res)[kMaxT]) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp[R];
    __m256 acc1[R], acc2[R];
    for (int k = 0; k < R; ++k) {
        wp[k] = w[k];
        acc1[k] = acc2[k] = _mm256_setzero_ps();
    }
    const TokBlk* tke = tb->even;
    const TokBlk* tko = tb->odd;
    const float* tde = tb->d_even;
    const float* tdo = tb->d_odd;

    for (int ip = 0; ip < npairs; ++ip) {
        const __m256i y0 = tke[ip].y;
        const __m256i seed0 = tke[ip].seed;
        const __m256 dv0 = _mm256_broadcast_ss(tde + ip);
        for (int k = 0; k < R; ++k) row_ahead(wp[k]);
        for (int k = 0; k < R; ++k) {
            const __m256i wu = decode_blk(wp[k], values, m4b, nibble);
            const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp[k]->e]);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed0, wu, y0);
#else
            const __m256i p = _mm256_add_epi32(seed0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y0), ones));
#endif
            acc1[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv0, sv), _mm256_cvtepi32_ps(p), acc1[k]);
        }
        const __m256i y1 = tko[ip].y;
        const __m256i seed1 = tko[ip].seed;
        const __m256 dv1 = _mm256_broadcast_ss(tdo + ip);
        for (int k = 0; k < R; ++k) {
            const __m256i wu = decode_blk(wp[k] + 1, values, m4b, nibble);
            const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp[k][1].e]);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed1, wu, y1);
#else
            const __m256i p = _mm256_add_epi32(seed1, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y1), ones));
#endif
            acc2[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv1, sv), _mm256_cvtepi32_ps(p), acc2[k]);
            wp[k] += 2;
        }
    }
    for (int k = 0; k < R; ++k) res[k][0] = hsum8(_mm256_add_ps(acc1[k], acc2[k]));
}

template <int NT>
inline void dot_half_1row(const block_mxfp4* p0, int npairs, const TokBlk* tk, const float* td, __m256* acc_out) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0[NT];
    for (int t = 0; t < NT; ++t) a0[t] = _mm256_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        const __m256i wu = decode_blk(p0, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        for (int t = 0; t < NT; ++t) {
            const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(tk[t].seed, wu, tk[t].y);
#else
            const __m256i p =
                _mm256_add_epi32(tk[t].seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, tk[t].y), ones));
#endif
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(p), a0[t]);
        }
        p0 += 2;
        tk += NT;
        td += NT;
    }
    for (int t = 0; t < NT; ++t) acc_out[t] = a0[t];
}

template <int NT>
inline void dot_half_2row(const block_mxfp4* p0, const block_mxfp4* p1, int npairs, const TokBlk* tk, const float* td,
                          __m256 (*acc_out)[NT]) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0[NT], a1[NT];
    for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm256_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        row_ahead(p1);
        const __m256i wu0 = decode_blk(p0, values, m4b, nibble);
        const __m256i wu1 = decode_blk(p1, values, m4b, nibble);
        const __m256 sv0 = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        const __m256 sv1 = _mm256_broadcast_ss(&kE8m0Lut.v[p1->e]);
        for (int t = 0; t < NT; ++t) {
            const __m256i y = tk[t].y;
            const __m256i seed = tk[t].seed;
            const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
            const __m256i q0 = _mm256_dpbusd_avx_epi32(seed, wu0, y);
            const __m256i q1 = _mm256_dpbusd_avx_epi32(seed, wu1, y);
#else
            const __m256i q0 = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, y), ones));
            const __m256i q1 = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, y), ones));
#endif
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv0), _mm256_cvtepi32_ps(q0), a0[t]);
            a1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv1), _mm256_cvtepi32_ps(q1), a1[t]);
        }
        p0 += 2;
        p1 += 2;
        tk += NT;
        td += NT;
    }
    for (int t = 0; t < NT; ++t) {
        acc_out[0][t] = a0[t];
        acc_out[1][t] = a1[t];
    }
}

template <int NT>
inline void rows_dot_2(const block_mxfp4* w0, const block_mxfp4* w1, int npairs, const TokBuf* tb,
                       float (*res)[kMaxT]) {
    if constexpr (NT == 1) {
        const block_mxfp4* w[2] = {w0, w1};
        rows_dot_1tok<2>(w, npairs, tb, res);
    } else if constexpr (NT <= kMaxFused2RowT) {
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        dot_half_2row<NT>(w0, w1, npairs, tb->even, tb->d_even, acc1);
        dot_half_2row<NT>(w0 + 1, w1 + 1, npairs, tb->odd, tb->d_odd, acc2);
        for (int k = 0; k < 2; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    } else {
        // Run both rows on the even half, then both on the odd half: zero accumulator spills in each 1-row pass
        // while keeping the active token half hot in L1D across both rows.
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        dot_half_1row<NT>(w0, npairs, tb->even, tb->d_even, acc1[0]);
        dot_half_1row<NT>(w1, npairs, tb->even, tb->d_even, acc1[1]);
        dot_half_1row<NT>(w0 + 1, npairs, tb->odd, tb->d_odd, acc2[0]);
        dot_half_1row<NT>(w1 + 1, npairs, tb->odd, tb->d_odd, acc2[1]);
        for (int k = 0; k < 2; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    }
}

template <int NT>
inline void rows_dot_1(const block_mxfp4* w0, int npairs, const TokBuf* tb, float (*res)[kMaxT]) {
    if constexpr (NT == 1) {
        const block_mxfp4* w[1] = {w0};
        rows_dot_1tok<1>(w, npairs, tb, res);
    } else {
        alignas(32) __m256 acc1[NT], acc2[NT];
        dot_half_1row<NT>(w0, npairs, tb->even, tb->d_even, acc1);
        dot_half_1row<NT>(w0 + 1, npairs, tb->odd, tb->d_odd, acc2);
        for (int t = 0; t < NT; ++t) res[0][t] = hsum8(_mm256_add_ps(acc1[t], acc2[t]));
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    int r = r0;
    if constexpr (NT == 1) {
        float res4[4][kMaxT];
        for (; r + 2 <= r1; r += 2) {
            const block_mxfp4* w4[4] = {
                (const block_mxfp4*) (blob + (size_t) r * gu_row),
                (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
                (const block_mxfp4*) (blob + (size_t) (r + 1) * gu_row),
                (const block_mxfp4*) (blob + up_off + (size_t) (r + 1) * gu_row),
            };
            rows_dot_1tok<4>(w4, npairs, tb, res4);
            ff[0][r] = swiglu(glu, res4[0][0], res4[1][0]);
            ff[0][r + 1] = swiglu(glu, res4[2][0], res4[3][0]);
        }
    }
    float res[2][kMaxT];
    for (; r < r1; ++r) {
        const block_mxfp4* wg = (const block_mxfp4*) (blob + (size_t) r * gu_row);
        const block_mxfp4* wu = (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row);
        rows_dot_2<NT>(wg, wu, npairs, tb, res);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    int r = r0;
    if constexpr (NT == 1) {
        float res4[4][kMaxT];
        for (; r + 4 <= r1; r += 4) {
            const block_mxfp4* w4[4] = {
                (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
                (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes),
            };
            rows_dot_1tok<4>(w4, npairs, tb, res4);
            for (int k = 0; k < 4; ++k) out[0][r + k] = res4[k][0];
        }
    }
    float res[2][kMaxT];
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* rA = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
        const block_mxfp4* rB = (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes);
        rows_dot_2<NT>(rA, rB, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t];
            out[t][r + 1] = res[1][t];
        }
    }
    if (r < r1) {
        const block_mxfp4* rA = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
        rows_dot_1<NT>(rA, npairs, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

// ---- Factored-bias, L1D K-tiled single-pass MXFP4 kernel ----
// Factors -12 * d_y * sum(y) out of the per-token inner loop into a single 8-lane FMA per weight block, cutting
// per-token activation footprint in half (32B vs 64B), eliminating per-token vpaddd, and sweeping weight rows
// contiguously in 64-block L1D tiles across 4 weight rows at a time.
constexpr int kMaxBlks = kMaxN / QK_MXFP4;
constexpr int kFastTileB = 64;

struct alignas(32) TokBufFast {
    __m256i y[kMaxT * kMaxBlks];
    float d[kMaxT * kMaxBlks];
    alignas(32) float bias[8 * kMaxBlks];
};

TokBufFast* tok_buf_fast() {
    alignas(32) static thread_local TokBufFast buf;
    return &buf;
}

template <int NT>
inline void prep_tokens_fast(const block_q8_0* const* y, int nb, TokBufFast* tb) {
    const __m256i bias12 = _mm256_set1_epi8(12);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i neg_ones = _mm256_set1_epi16(-1);
#endif
    for (int b = 0; b < nb; ++b) {
        __m256i* dy = tb->y + (size_t) b * NT;
        float* fd = tb->d + (size_t) b * NT;
        float* fb = tb->bias + (size_t) b * 8;
        for (int t = 0; t < NT; ++t) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[t][b].qs);
            dy[t] = q;
            const float dv = h2f(y[t][b].d);
            fd[t] = dv;
#if BASALT_MXFP4_VNNI
            const __m256i s8 = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias12, q));
#else
            const __m256i s8 = _mm256_madd_epi16(_mm256_maddubs_epi16(bias12, q), neg_ones);
#endif
            const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
            const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(0, 1, 0, 1)));
            fb[t] = (float) _mm_cvtsi128_si32(s1) * dv;
        }
        for (int t = NT; t < 8; ++t) fb[t] = 0.0f;
    }
}

template <int R>
inline void fast_dot_1tok(const block_mxfp4* const* w, int nb, const TokBufFast* tb, float (*res)[kMaxT]) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp[R];
    __m256 acc[R];
    float bsum[R];
    for (int k = 0; k < R; ++k) {
        wp[k] = w[k];
        acc[k] = _mm256_setzero_ps();
        bsum[k] = 0.0f;
    }
    const __m256i* ty = tb->y;
    const float* td = tb->d;
    const float* tb_bias = tb->bias;
    for (int b = 0; b < nb; ++b) {
        const __m256i y = ty[b];
        const __m256 dv = _mm256_broadcast_ss(td + b);
        const float bf = tb_bias[(size_t) b * 8];
        for (int k = 0; k < R; ++k) {
            const __m256i wu = decode_blk(wp[k], values, m4b, nibble);
            const float sf = kE8m0Lut.v[wp[k]->e];
            const __m256 sv = _mm256_set1_ps(sf);
            bsum[k] = std::fmaf(sf, bf, bsum[k]);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(zero, wu, y);
#else
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y), ones);
#endif
            acc[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(p), acc[k]);
            ++wp[k];
        }
    }
    for (int k = 0; k < R; ++k) res[k][0] = hsum8(acc[k]) + bsum[k];
}

template <int NT>
inline void fast_tile_1row(const block_mxfp4* p0, int len, const __m256i* ty, const float* td, const float* tb_bias,
                           __m256* acc_io, __m256& bacc_io) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0[NT];
    for (int t = 0; t < NT; ++t) a0[t] = acc_io[t];
    __m256 bacc = bacc_io;

    for (int b = 0; b < len; ++b) {
        const __m256i wu = decode_blk(p0, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        bacc = _mm256_fmadd_ps(sv, _mm256_load_ps(tb_bias), bacc);
        for (int t = 0; t < NT; ++t) {
            const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(zero, wu, ty[t]);
#else
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, ty[t]), ones);
#endif
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(p), a0[t]);
        }
        ++p0;
        ty += NT;
        td += NT;
        tb_bias += 8;
    }
    for (int t = 0; t < NT; ++t) acc_io[t] = a0[t];
    bacc_io = bacc;
}

template <int NT>
inline void fast_tile_2row(const block_mxfp4* p0, const block_mxfp4* p1, int len, const __m256i* ty, const float* td,
                           const float* tb_bias, __m256* acc0_io, __m256* acc1_io, __m256& bacc0_io,
                           __m256& bacc1_io) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0[NT], a1[NT];
    for (int t = 0; t < NT; ++t) {
        a0[t] = acc0_io[t];
        a1[t] = acc1_io[t];
    }
    __m256 b0 = bacc0_io;
    __m256 b1 = bacc1_io;

    for (int b = 0; b < len; ++b) {
        const __m256i wu0 = decode_blk(p0, values, m4b, nibble);
        const __m256i wu1 = decode_blk(p1, values, m4b, nibble);
        const __m256 sv0 = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        const __m256 sv1 = _mm256_broadcast_ss(&kE8m0Lut.v[p1->e]);
        const __m256 bv = _mm256_load_ps(tb_bias);
        b0 = _mm256_fmadd_ps(sv0, bv, b0);
        b1 = _mm256_fmadd_ps(sv1, bv, b1);
        for (int t = 0; t < NT; ++t) {
            const __m256i y = ty[t];
            const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
            const __m256i q0 = _mm256_dpbusd_avx_epi32(zero, wu0, y);
            const __m256i q1 = _mm256_dpbusd_avx_epi32(zero, wu1, y);
#else
            const __m256i q0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, y), ones);
            const __m256i q1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, y), ones);
#endif
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv0), _mm256_cvtepi32_ps(q0), a0[t]);
            a1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv1), _mm256_cvtepi32_ps(q1), a1[t]);
        }
        ++p0;
        ++p1;
        ty += NT;
        td += NT;
        tb_bias += 8;
    }
    for (int t = 0; t < NT; ++t) {
        acc0_io[t] = a0[t];
        acc1_io[t] = a1[t];
    }
    bacc0_io = b0;
    bacc1_io = b1;
}

template <int R, int NT>
inline void fast_dot_rows(const block_mxfp4* const* w, int nb, const TokBufFast* tb, float (*res)[kMaxT]) {
    if constexpr (NT == 1) {
        fast_dot_1tok<R>(w, nb, tb, res);
        return;
    }
    constexpr int kFuse2MaxT = BASALT_MXFP4_VNNI ? 3 : 2;
    alignas(32) __m256 acc[R][NT];
    alignas(32) __m256 bacc[R];
    for (int k = 0; k < R; ++k) {
        bacc[k] = _mm256_setzero_ps();
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    }
    const int step = (nb * NT <= 640) ? nb : kFastTileB;
    for (int b0 = 0; b0 < nb; b0 += step) {
        const int len = (nb - b0 < step) ? (nb - b0) : step;
        const __m256i* ty = tb->y + (size_t) b0 * NT;
        const float* td = tb->d + (size_t) b0 * NT;
        const float* tb_bias = tb->bias + (size_t) b0 * 8;
        if constexpr (NT <= kFuse2MaxT && R >= 2) {
            for (int k = 0; k < R; k += 2) {
                fast_tile_2row<NT>(w[k] + b0, w[k + 1] + b0, len, ty, td, tb_bias, acc[k], acc[k + 1], bacc[k],
                                   bacc[k + 1]);
            }
        } else {
            for (int k = 0; k < R; ++k) {
                fast_tile_1row<NT>(w[k] + b0, len, ty, td, tb_bias, acc[k], bacc[k]);
            }
        }
    }
    for (int k = 0; k < R; ++k) {
        alignas(32) float bs[8];
        _mm256_store_ps(bs, bacc[k]);
        for (int t = 0; t < NT; ++t) res[k][t] = hsum8(acc[k][t]) + bs[t];
    }
}

template <int NT>
void gu_rows_fast(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
                  float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_MXFP4;
    TokBufFast* tb = tok_buf_fast();
    prep_tokens_fast<NT>(y, nb, tb);
    int r = r0;
    float res4[4][kMaxT];
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* w4[4] = {
            (const block_mxfp4*) (blob + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + (size_t) (r + 1) * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) (r + 1) * gu_row),
        };
        fast_dot_rows<4, NT>(w4, nb, tb, res4);
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res4[0][t], res4[1][t]);
            ff[t][r + 1] = swiglu(glu, res4[2][t], res4[3][t]);
        }
    }
    if (r < r1) {
        float res2[2][kMaxT];
        const block_mxfp4* w2[2] = {
            (const block_mxfp4*) (blob + (size_t) r * gu_row),
            (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row),
        };
        fast_dot_rows<2, NT>(w2, nb, tb, res2);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res2[0][t], res2[1][t]);
    }
}

template <int NT>
void down_rows_fast(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                    int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_MXFP4;
    TokBufFast* tb = tok_buf_fast();
    prep_tokens_fast<NT>(y, nb, tb);
    int r = r0;
    float res4[4][kMaxT];
    for (; r + 4 <= r1; r += 4) {
        const block_mxfp4* w4[4] = {
            (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes),
        };
        fast_dot_rows<4, NT>(w4, nb, tb, res4);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res4[0][t];
            out[t][r + 1] = res4[1][t];
            out[t][r + 2] = res4[2][t];
            out[t][r + 3] = res4[3][t];
        }
    }
    if (r + 2 <= r1) {
        float res2[2][kMaxT];
        const block_mxfp4* w2[2] = {
            (const block_mxfp4*) (w0 + (size_t) r * row_bytes),
            (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes),
        };
        fast_dot_rows<2, NT>(w2, nb, tb, res2);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res2[0][t];
            out[t][r + 1] = res2[1][t];
        }
        r += 2;
    }
    if (r < r1) {
        float res1[1][kMaxT];
        const block_mxfp4* w1[1] = {(const block_mxfp4*) (w0 + (size_t) r * row_bytes)};
        fast_dot_rows<1, NT>(w1, nb, tb, res1);
        for (int t = 0; t < NT; ++t) out[t][r] = res1[0][t];
    }
}

}  // namespace

void BASALT_MXFP4_EXPORT(mxfp4_256_gu_rows)(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                            const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 8: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows)(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                              float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1); break;
            case 8: down_rows<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_gu_rows_fast)(const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                                 const SwiGlu& glu, const void* const* act, int nt, float* const* ff,
                                                 int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows_fast<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows_fast<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows_fast<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows_fast<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows_fast<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows_fast<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows_fast<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 8: gu_rows_fast<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows_fast)(const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                                   int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows_fast<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows_fast<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows_fast<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows_fast<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows_fast<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows_fast<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows_fast<7>(w, row_bytes, n, a, o, r0, r1); break;
            case 8: down_rows_fast<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
