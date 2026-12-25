/* tests/test_vecfp.py's driver: compares every rewritten instruction in nx2/vecfp.py against A64_NO_VECFP=1 across
   random full-Ctx states (including guest memory for LD1) and special-value sweeps, then measures ns/op at -O1. */
static unsigned char test_mem[4096];
#define A64_HOST_BASE ((uintptr_t)test_mem)
#include "a64.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x86_test_host.h"
#include "vecfp_lifted.h"

static uint64_t rs;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static uint32_t r32(void) { return (uint32_t)(rnd() >> 16); }
static uint32_t rbelow(uint32_t n) { return (uint32_t)(((rnd() >> 32) * n) >> 32); }
static uint32_t mkf(uint32_t sign, int e, uint32_t frac) { return (sign << 31) | ((uint32_t)e << 23) | (frac & 0x7fffff); }

static uint32_t any_f32(void) {
    const uint32_t s = r32() & 1;
    switch (rbelow(12)) {
    case 0: return s << 31;
    case 1: return mkf(s, 0, (r32() & 0x7fffff) | 1);
    case 2: return mkf(s, 1, r32() & 7);
    case 3: return mkf(s, 254, 0x7fffff - (r32() & 7));
    case 4: return mkf(s, 255, 0);
    case 5: return mkf(s, 255, (r32() & 0x3fffff) | 1);         /* sNaN */
    case 6: return mkf(s, 255, 0x400000 | (r32() & 0x3fffff));  /* qNaN */
    default: return mkf(s, 1 + (int)rbelow(254), r32());
    }
}

static uint64_t any_u64(void) {
    switch (rbelow(8)) {
    case 0: return 0;
    case 1: return ~UINT64_C(0);
    case 2: return UINT64_C(0xFFFFFFFF);
    case 3: return UINT64_C(1) << rbelow(64);
    case 4: return ~(UINT64_C(1) << rbelow(64));
    default: return rnd();
    }
}

static void gen_state(uint64_t *fpcr, uint64_t *fpsr) {
    uint64_t cr = 0, sr = 0;
    if (rbelow(2)) cr |= 1u << 24;               /* FZ */
    if (rbelow(6) == 0) cr |= 1u << 25;          /* DN */
    if (rbelow(8) == 0) cr |= (uint64_t)rbelow(4) << 22;
    if (rbelow(32) == 0) cr |= RECOMP_FPX_INHIBIT;
    static const uint32_t bits[6] = {1, 2, 4, 8, 16, 128};
    for (int k = 0; k < 6; k++)
        if (k == 4 ? rbelow(6) != 0 : rbelow(3) != 0) sr |= bits[k];
    *fpcr = cr;
    *fpsr = sr;
}

static void set_lane(Ctx *c, int reg, int lane, uint32_t v) { memcpy((uint8_t *)c->vreg[reg] + 4 * lane, &v, 4); }
static uint64_t checks, mismatches;

static void check_one(int k, const Ctx *start) {
    static Ctx a, b;
    memcpy(&a, start, sizeof a);
    memcpy(&b, start, sizeof b);
    CASES[k].old(&a);
    CASES[k].now(&b);
    checks++;
    if (memcmp(&a, &b, sizeof a) != 0) {
        if (mismatches++ < 16) {
            printf("MISMATCH [%d] %s: fpcr %#llx fpsr %#llx -> old %#llx now %#llx, x0 old %#llx now %#llx\n",
                   k, CASES[k].name, (unsigned long long)start->fpcr, (unsigned long long)start->fpsr,
                   (unsigned long long)a.fpsr, (unsigned long long)b.fpsr,
                   (unsigned long long)a.x[0], (unsigned long long)b.x[0]);
            for (int r = 0; r < 3; r++)
                printf("  v%d: old %016llx_%016llx now %016llx_%016llx\n", r,
                       (unsigned long long)a.vreg[r][1], (unsigned long long)a.vreg[r][0],
                       (unsigned long long)b.vreg[r][1], (unsigned long long)b.vreg[r][0]);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (!test_cpu_runs_build()) {
        printf("skipped: this CPU lacks an extension this build may use\n");
        return 3;
    }
    rs = 0x12345678ULL;
    for (size_t i = 0; i < sizeof test_mem; i++) test_mem[i] = (unsigned char)(rnd() & 0xff);
    static Ctx start;
    const int ncases = (int)(sizeof CASES / sizeof CASES[0]);

    if (!strcmp(argv[1], "random")) {
        const uint64_t n = argc > 2 ? strtoull(argv[2], 0, 10) : 5000;
        rs = argc > 3 ? strtoull(argv[3], 0, 10) : 1;
        for (int k = 0; k < ncases; k++) {
            for (uint64_t i = 0; i < n; i++) {
                memset(&start, 0, sizeof start);
                for (int r = 0; r < 8; r++) {
                    start.x[r] = any_u64();
                    for (int l = 0; l < 4; l++) set_lane(&start, r, l, any_f32());
                }
                start.x[1] = 64 + (rbelow(128) * 8);  /* safe guest offset inside test_mem for LD1 */
                gen_state(&start.fpcr, &start.fpsr);
                check_one(k, &start);
            }
        }
    } else if (!strcmp(argv[1], "sweep")) {
        rs = 99;
        const uint32_t sp[] = {
            0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
            0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
            0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00012u,
            0x7f800001u, 0xff800034u
        };
        const int nsp = (int)(sizeof sp / sizeof sp[0]);
        for (int k = 0; k < ncases; k++) {
            for (int i = 0; i < nsp; i++) {
                for (int j = 0; j < nsp; j++) {
                    for (int m = 0; m < 4; m++) {
                        memset(&start, 0, sizeof start);
                        start.x[1] = 128;
                        start.x[2] = (i == 0 && j == 0) ? 0 : (i == 1 && j == 1) ? ~UINT64_C(0) : ((uint64_t)sp[i] << 32) | sp[j];
                        for (int l = 0; l < 4; l++) {
                            set_lane(&start, 0, l, sp[(i + j + l) % nsp]);
                            set_lane(&start, 1, l, l == (m & 3) ? sp[i] : sp[(i + l) % nsp]);
                            set_lane(&start, 2, l, sp[j]);
                        }
                        start.fpcr = ((m & 1) ? (1u << 24) : 0) | ((m & 2) ? (1u << 25) : 0);
                        start.fpsr = (m & 1) ? 0x10 : 0;
                        check_one(k, &start);
                    }
                }
            }
        }
    } else if (!strcmp(argv[1], "time")) {
        const int reps = 3000000;
        enum { NSTATE = 8 };
        static Ctx pristine[NSTATE], st[NSTATE];
        rs = 17;
        for (int s = 0; s < NSTATE; s++) {
            memset(&pristine[s], 0, sizeof pristine[s]);
            for (int r = 0; r < 8; r++) {
                pristine[s].x[r] = rnd() | 0x1000ULL;
                for (int l = 0; l < 4; l++) set_lane(&pristine[s], r, l, mkf(r32() & 1, 120 + (int)rbelow(15), r32()));
            }
            pristine[s].x[1] = 128;
            pristine[s].fpcr = 1u << 24;
            pristine[s].fpsr = 0x10;
        }
        const int pick[] = {9, 14, 18, 24, 28, 30, 36, 43, 46, 50};
        for (unsigned pi = 0; pi < sizeof pick / sizeof pick[0]; pi++) {
            int k = pick[pi];
            double best[2] = {1e30, 1e30};
            for (int round = 0; round < 5; round++) {
                for (int w = 0; w < 2; w++) {
                    memcpy(st, pristine, sizeof st);
                    void (*fn)(Ctx *) = w ? CASES[k].now : CASES[k].old;
                    const double t0 = test_now_ns();
                    for (int i = 0; i < reps; i++) {
                        st[i & (NSTATE - 1)].x[1] = 128;
                        fn(&st[i & (NSTATE - 1)]);
                    }
                    const double ns = (test_now_ns() - t0) / reps;
                    if (ns < best[w]) best[w] = ns;
                }
            }
            printf("%-32s before %6.2f ns, now %6.2f ns (%.1fx)\n",
                   CASES[k].name, best[0], best[1], best[0] / best[1]);
        }
        return 0;
    } else {
        return 2;
    }
    printf("vecfp %s: %llu checks over %d guest words, %llu mismatches\n",
           argv[1], (unsigned long long)checks, ncases, (unsigned long long)mismatches);
    return mismatches != 0;
}
