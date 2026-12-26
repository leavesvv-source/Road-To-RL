// Native C++17 tactical hand evaluator and subset selector for BalatroZero.
// Semantically identical to stage2/tactics.py (estimate_play_score + Tactics.choose loop).
//
// Build (Linux or macOS):
//   g++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC stage3/fast_score.cpp -o stage3/libfast_score.so

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

static constexpr int MAX_HAND = 64;
static constexpr int MAX_JOKERS = 64;
static constexpr int MAX_SUBSETS = 800;
static constexpr int MAX_STRAIGHT_WINS = 256;

static constexpr double RANK_CHIPS[13] = {
    2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.0, 10.0, 10.0, 11.0
};

struct CardInfo {
    double add_chips;
    double add_mult;
    double c_xmult;
    double ed_xmult;
    int8_t rank;             // -1 if None, else 0..12
    uint8_t suit_mask;       // 4-bit effective suit mask
    uint8_t face_down;
    uint8_t debuff;
    uint8_t is_stone;        // key == "m_stone"
    uint8_t is_active_stone; // !face_down && key == "m_stone" && !debuff
    uint8_t is_red_seal;
    uint8_t is_steel;
    uint8_t is_glass;
    uint8_t is_gold_or_blue;
    uint8_t _pad[6];
};

enum JokerOpKind : int32_t {
    OP_NONE = 0,
    OP_CONST = 1,
    OP_COND_PAIR = 2,
    OP_COND_THREE = 3,
    OP_COND_TWO_PAIR = 4,
    OP_COND_FOUR = 5,
    OP_COND_STRAIGHT = 6,
    OP_COND_FLUSH = 7,
    OP_COND_HALF = 8,
    OP_SUPERNOVA = 9,
    OP_CARD_SHARP = 10,
    OP_BLACKBOARD = 11,
    OP_RAISED_FIST = 12,
};

struct JokerOp {
    double dc;
    double dm;
    double dx;
    int32_t op;
    uint8_t ed_foil;
    uint8_t ed_holo;
    uint8_t ed_poly;
    uint8_t _pad;
};

enum JokerFlagBits : uint32_t {
    JF_FOUR_FINGERS = 1u << 0,
    JF_SHORTCUT     = 1u << 1,
    JF_SMEARED      = 1u << 2,
    JF_SPLASH       = 1u << 3,
    JF_HANGING_CHAD = 1u << 4,
    JF_PHOTOGRAPH   = 1u << 5,
    JF_BARON        = 1u << 6,
    JF_MIME         = 1u << 7,
    JF_SOCK         = 1u << 8,
    JF_HACK         = 1u << 9,
    JF_SCARY        = 1u << 10,
    JF_SMILEY       = 1u << 11,
    JF_EVEN_STEVEN  = 1u << 12,
    JF_ODD_TODD     = 1u << 13,
    JF_SCHOLAR      = 1u << 14,
    JF_WALKIE       = 1u << 15,
    JF_FIBONACCI    = 1u << 16,
    JF_TRIBOULET    = 1u << 17,
    JF_PAREIDOLIA   = 1u << 18,
    JF_ARROWHEAD    = 1u << 19,
    JF_ONYX         = 1u << 20,
    JF_LUSTY        = 1u << 21,
    JF_GREEDY       = 1u << 22,
    JF_WRATHFUL     = 1u << 23,
    JF_GLUTTONOUS   = 1u << 24,
    JF_SHOOT_MOON   = 1u << 25,
};

struct EvalContext {
    CardInfo cards[MAX_HAND];
    JokerOp jokers[MAX_JOKERS];
    double hand_chips[12];
    double hand_mult[12];
    double hand_played_plus1[12];
    uint8_t hand_played_this_round[12];
    uint32_t joker_flags;
    uint32_t banned_hand_mask;
    int32_t n_cards;
    int32_t n_jokers;
    uint8_t boss_psychic;
    uint8_t boss_eye_or_mouth;
    uint8_t boss_arm;
    uint8_t _pad;
};

struct SelectResult {
    double max_est;
    int32_t n_cands;
    int32_t has_win;
    int32_t any_unbanned;
    int32_t win_len;
    int32_t win_sub[5];
    int32_t play_len;
    int32_t play_sub[5];
};

// Reversed straight window bitmasks for modes:
// 0: (shortcut=false, min_sf=5)
// 1: (shortcut=false, min_sf=4)
// 2: (shortcut=true,  min_sf=5)
// 3: (shortcut=true,  min_sf=4)
static uint16_t g_straight_wins[4][MAX_STRAIGHT_WINS];
static int32_t g_straight_win_counts[4] = {0, 0, 0, 0};

struct CandScore {
    double ll;
    double est;
    uint8_t banned;
    uint8_t sub_len;
    int8_t sub[5];
    uint8_t _pad;
};

static inline void eval_subset_core(
    const EvalContext& ctx,
    const int32_t* sub,
    int32_t sub_len,
    double& out_est,
    double& out_cons,
    int32_t& out_htype,
    uint8_t& out_banned
) {
    // Psychic requires 5 cards to score
    if (ctx.boss_psychic && sub_len < 5) {
        out_est = 0.0;
        out_cons = 0.0;
        out_htype = 0; // High Card
        out_banned = 1;
        return;
    }

    const uint32_t jf = ctx.joker_flags;
    const bool four_fingers = (jf & JF_FOUR_FINGERS) != 0;
    const bool shortcut = (jf & JF_SHORTCUT) != 0;
    const bool splash = (jf & JF_SPLASH) != 0;
    const int min_sf = four_fingers ? 4 : 5;

    uint8_t r_cnt[13] = {0};
    uint16_t rank_mask = 0;
    int distinct_ranks = 0;
    uint8_t suit_cnt[4] = {0, 0, 0, 0};
    uint8_t suit_sub_mask[4] = {0, 0, 0, 0};
    uint8_t stone_sub_mask = 0;
    bool any_face_down_played = false;

    for (int j = 0; j < sub_len; ++j) {
        const CardInfo& c = ctx.cards[sub[j]];
        const uint8_t bit = static_cast<uint8_t>(1u << j);
        if (c.face_down) {
            any_face_down_played = true;
            continue;
        }
        if (c.is_active_stone) {
            stone_sub_mask |= bit;
            continue;
        }
        if (c.rank >= 0) {
            if (r_cnt[c.rank] == 0) {
                ++distinct_ranks;
                rank_mask |= static_cast<uint16_t>(1u << c.rank);
            }
            ++r_cnt[c.rank];
        }
        const uint8_t sm = c.suit_mask;
        if (sm & 1u) { ++suit_cnt[0]; suit_sub_mask[0] |= bit; }
        if (sm & 2u) { ++suit_cnt[1]; suit_sub_mask[1] |= bit; }
        if (sm & 4u) { ++suit_cnt[2]; suit_sub_mask[2] |= bit; }
        if (sm & 8u) { ++suit_cnt[3]; suit_sub_mask[3] |= bit; }
    }

    // Flush check
    uint8_t flush_mask = 0;
    uint8_t best_flush_cnt = 0;
    for (int si = 0; si < 4; ++si) {
        if (suit_cnt[si] >= min_sf && suit_cnt[si] > best_flush_cnt) {
            best_flush_cnt = suit_cnt[si];
            flush_mask = suit_sub_mask[si];
        }
    }
    const bool has_flush = (best_flush_cnt >= min_sf);

    // Straight check (highest-value straight first, matching reversed(_STRAIGHT_WINS_CACHE))
    uint8_t straight_mask = 0;
    bool has_straight = false;
    if (distinct_ranks >= min_sf) {
        const int mode = (shortcut ? 2 : 0) + (four_fingers ? 1 : 0);
        const uint16_t* wins = g_straight_wins[mode];
        const int nw = g_straight_win_counts[mode];
        for (int wi = 0; wi < nw; ++wi) {
            const uint16_t wm = wins[wi];
            if ((rank_mask & wm) == wm) {
                int s_cnt = 0;
                for (int j = 0; j < sub_len; ++j) {
                    const CardInfo& c = ctx.cards[sub[j]];
                    if (!c.face_down && !c.is_active_stone && c.rank >= 0 && ((wm >> c.rank) & 1u)) {
                        straight_mask |= static_cast<uint8_t>(1u << j);
                        ++s_cnt;
                    }
                }
                has_straight = (s_cnt >= min_sf);
                break;
            }
        }
    }

    // Top 2 rank groups sorted by (count desc, rank desc)
    int c0 = 0, r0 = -1;
    int c1 = 0, r1 = -1;
    if (rank_mask != 0) {
        for (int r = 12; r >= 0; --r) {
            const int cnt = r_cnt[r];
            if (cnt == 0) continue;
            if (cnt > c0) {
                c1 = c0; r1 = r0;
                c0 = cnt; r0 = r;
            } else if (cnt > c1) {
                c1 = cnt; r1 = r;
            }
        }
    }

    auto rank_sub_mask = [&](int target_r) -> uint8_t {
        uint8_t m = 0;
        for (int j = 0; j < sub_len; ++j) {
            const CardInfo& c = ctx.cards[sub[j]];
            if (!c.face_down && !c.is_active_stone && c.rank == target_r) {
                m |= static_cast<uint8_t>(1u << j);
            }
        }
        return m;
    };

    int32_t htype;
    uint8_t score_mask = 0;
    if (c0 >= 5 && has_flush) {
        htype = 11; // Flush Five
        score_mask = rank_sub_mask(r0);
    } else if (c0 >= 3 && c1 >= 2 && has_flush) {
        htype = 10; // Flush House
        score_mask = rank_sub_mask(r0) | rank_sub_mask(r1);
    } else if (c0 >= 5) {
        htype = 9; // Five of a Kind
        score_mask = rank_sub_mask(r0);
    } else if (has_flush && has_straight) {
        htype = 8; // Straight Flush
        score_mask = flush_mask | straight_mask;
    } else if (c0 >= 4) {
        htype = 7; // Four of a Kind
        score_mask = rank_sub_mask(r0);
    } else if (c0 >= 3 && c1 >= 2) {
        htype = 6; // Full House
        score_mask = rank_sub_mask(r0) | rank_sub_mask(r1);
    } else if (has_flush) {
        htype = 5; // Flush
        score_mask = flush_mask;
    } else if (has_straight) {
        htype = 4; // Straight
        score_mask = straight_mask;
    } else if (c0 >= 3) {
        htype = 3; // Three of a Kind
        score_mask = rank_sub_mask(r0);
    } else if (c0 >= 2 && c1 >= 2) {
        htype = 2; // Two Pair
        score_mask = rank_sub_mask(r0) | rank_sub_mask(r1);
    } else if (c0 >= 2) {
        htype = 1; // Pair
        score_mask = rank_sub_mask(r0);
    } else {
        htype = 0; // High Card
        if (r0 >= 0) {
            for (int j = 0; j < sub_len; ++j) {
                const CardInfo& c = ctx.cards[sub[j]];
                if (!c.face_down && !c.is_active_stone && c.rank == r0) {
                    score_mask = static_cast<uint8_t>(1u << j);
                    break;
                }
            }
        }
    }

    if (splash) {
        score_mask = static_cast<uint8_t>((1u << sub_len) - 1u);
    } else {
        score_mask |= stone_sub_mask;
    }

    // Eye / Mouth boss constraints
    if ((ctx.banned_hand_mask >> htype) & 1u) {
        out_est = 0.0;
        out_cons = 0.0;
        out_htype = htype;
        out_banned = 1;
        return;
    }

    double chips = ctx.hand_chips[htype];
    double mult = ctx.hand_mult[htype];

    // 1) Scoring cards left-to-right
    const bool has_hanging_chad = (jf & JF_HANGING_CHAD) != 0;
    const bool has_photo        = (jf & JF_PHOTOGRAPH) != 0;
    const bool has_sock         = (jf & JF_SOCK) != 0;
    const bool has_hack         = (jf & JF_HACK) != 0;
    const bool has_scary        = (jf & JF_SCARY) != 0;
    const bool has_smiley       = (jf & JF_SMILEY) != 0;
    const bool has_even_steven  = (jf & JF_EVEN_STEVEN) != 0;
    const bool has_odd_todd     = (jf & JF_ODD_TODD) != 0;
    const bool has_scholar      = (jf & JF_SCHOLAR) != 0;
    const bool has_walkie       = (jf & JF_WALKIE) != 0;
    const bool has_fib          = (jf & JF_FIBONACCI) != 0;
    const bool has_trib         = (jf & JF_TRIBOULET) != 0;
    const bool has_pareidolia   = (jf & JF_PAREIDOLIA) != 0;
    const bool has_arrowhead    = (jf & JF_ARROWHEAD) != 0;
    const bool has_onyx         = (jf & JF_ONYX) != 0;
    const bool has_lusty        = (jf & JF_LUSTY) != 0;
    const bool has_greedy       = (jf & JF_GREEDY) != 0;
    const bool has_wrathful     = (jf & JF_WRATHFUL) != 0;
    const bool has_glut         = (jf & JF_GLUTTONOUS) != 0;

    bool first_face_seen = false;
    int pos = 0;
    for (int j = 0; j < sub_len; ++j) {
        if (((score_mask >> j) & 1u) == 0) continue;
        const int cur_pos = pos++;
        const CardInfo& c = ctx.cards[sub[j]];
        if (c.face_down || c.debuff) continue;

        const bool is_stone = (c.is_stone != 0);
        const int r = c.rank;
        const bool is_face = (!is_stone) && (has_pareidolia || (r == 9 || r == 10 || r == 11));

        int reps = 1;
        if (c.is_red_seal) reps += 1;
        if (cur_pos == 0 && has_hanging_chad) reps += 2;
        if (is_face && has_sock) reps += 1;
        if ((!is_stone) && (r >= 0 && r <= 3) && has_hack) reps += 1;

        const uint8_t sm = c.suit_mask;
        for (int rep = 0; rep < reps; ++rep) {
            chips += c.add_chips;
            mult += c.add_mult;
            if (c.c_xmult > 1.0) {
                mult *= c.c_xmult;
            }
            if (c.ed_xmult > 1.0) {
                mult *= c.ed_xmult;
            }

            if (is_face) {
                if (has_scary) chips += 30.0;
                if (has_smiley) mult += 5.0;
                if (has_photo && !first_face_seen) {
                    mult *= 2.0;
                    first_face_seen = true;
                }
            }
            if ((!is_stone) && r >= 0) {
                if (has_even_steven && (r == 0 || r == 2 || r == 4 || r == 6 || r == 8)) {
                    mult += 4.0;
                }
                if (has_odd_todd && (r == 1 || r == 3 || r == 5 || r == 7 || r == 12)) {
                    chips += 31.0;
                }
                if (has_scholar && r == 12) {
                    chips += 20.0;
                    mult += 4.0;
                }
                if (has_walkie && (r == 2 || r == 8)) {
                    chips += 10.0;
                    mult += 4.0;
                }
                if (has_fib && (r == 0 || r == 1 || r == 3 || r == 6 || r == 12)) {
                    mult += 8.0;
                }
                if (has_trib && (r == 10 || r == 11)) {
                    mult *= 2.0;
                }
            }
            if (sm & 0b0001) {
                if (has_wrathful) mult += 3.0;
                if (has_arrowhead) chips += 50.0;
            }
            if (sm & 0b0010) {
                if (has_lusty) mult += 3.0;
            }
            if (sm & 0b0100) {
                if (has_greedy) mult += 3.0;
            }
            if (sm & 0b1000) {
                if (has_glut) mult += 3.0;
                if (has_onyx) mult += 7.0;
            }
        }
    }

    // 2) Held-in-hand effects
    uint64_t played_mask = 0;
    for (int j = 0; j < sub_len; ++j) {
        played_mask |= (1ULL << sub[j]);
    }
    const int n_held = ctx.n_cards - sub_len;
    const bool has_baron = (jf & JF_BARON) != 0;
    const bool has_mime = (jf & JF_MIME) != 0;
    const bool has_shoot_moon = (jf & JF_SHOOT_MOON) != 0;

    bool all_held_black = true;
    bool has_lowest_held = false;
    double lowest_held_rank_chips = 0.0;

    for (int idx = 0; idx < ctx.n_cards; ++idx) {
        if ((played_mask >> idx) & 1ULL) continue;
        const CardInfo& c = ctx.cards[idx];
        if (c.face_down) {
            all_held_black = false;
            continue;
        }
        if ((c.suit_mask & 0b1001) == 0) {
            all_held_black = false;
        }
        if (c.debuff) continue;

        if ((!c.is_stone) && c.rank >= 0) {
            const double rc = RANK_CHIPS[c.rank];
            if (!has_lowest_held || rc < lowest_held_rank_chips) {
                lowest_held_rank_chips = rc;
                has_lowest_held = true;
            }
        }
        if (c.is_steel || (has_baron && c.rank == 11) || (has_shoot_moon && c.rank == 10)) {
            const int reps = 1 + static_cast<int>(c.is_red_seal) + (has_mime ? 1 : 0);
            for (int rep = 0; rep < reps; ++rep) {
                if (c.is_steel) mult *= 1.5;
                if (has_baron && c.rank == 11) mult *= 1.5;
                if (has_shoot_moon && c.rank == 10) mult += 13.0;
            }
        }
    }

    // 3) Independent joker scoring (left-to-right)
    const bool has_pair       = (c0 >= 2);
    const bool has_two_pair   = (c0 >= 2 && c1 >= 2);
    const bool has_three      = (c0 >= 3);
    const bool has_four       = (c0 >= 4);
    const bool has_straight_c = (htype == 4 || htype == 8);
    const bool has_flush_c    = (htype == 5 || htype == 8 || htype == 10 || htype == 11);

    for (int ji = 0; ji < ctx.n_jokers; ++ji) {
        const JokerOp& j = ctx.jokers[ji];
        if (j.ed_foil) chips += 50.0;
        else if (j.ed_holo) mult += 10.0;

        bool cond = false;
        switch (j.op) {
            case OP_NONE:
                break;
            case OP_CONST:
                cond = true;
                break;
            case OP_COND_PAIR:
                cond = has_pair;
                break;
            case OP_COND_THREE:
                cond = has_three;
                break;
            case OP_COND_TWO_PAIR:
                cond = has_two_pair;
                break;
            case OP_COND_FOUR:
                cond = has_four;
                break;
            case OP_COND_STRAIGHT:
                cond = has_straight_c;
                break;
            case OP_COND_FLUSH:
                cond = has_flush_c;
                break;
            case OP_COND_HALF:
                cond = (sub_len <= 3);
                break;
            case OP_SUPERNOVA:
                mult += ctx.hand_played_plus1[htype];
                break;
            case OP_CARD_SHARP:
                if (ctx.hand_played_this_round[htype]) {
                    mult *= 3.0;
                }
                break;
            case OP_BLACKBOARD:
                if (all_held_black && n_held > 0) {
                    mult *= 3.0;
                }
                break;
            case OP_RAISED_FIST:
                if (has_lowest_held) {
                    mult += 2.0 * lowest_held_rank_chips;
                }
                break;
            default:
                break;
        }
        if (cond) {
            chips += j.dc;
            mult += j.dm;
            if (j.dx > 1.0) {
                mult *= j.dx;
            }
        }
        if (j.ed_poly) {
            mult *= 1.5;
        }
    }

    double score = chips * mult;
    if (score < 0.0) score = 0.0;
    double cons;
    if (any_face_down_played && ctx.boss_eye_or_mouth) {
        cons = 0.0;
    } else if (any_face_down_played) {
        cons = score * 0.85;
    } else if (ctx.boss_arm) {
        cons = score * 0.70;
    } else {
        cons = score * 0.95;
    }
    out_est = score;
    out_cons = cons;
    out_htype = htype;
    out_banned = 0;
}

} // namespace

extern "C" {

int32_t check_struct_sizes(int32_t s_card, int32_t s_joker, int32_t s_ctx, int32_t s_res) {
    return (s_card == static_cast<int32_t>(sizeof(CardInfo)) &&
            s_joker == static_cast<int32_t>(sizeof(JokerOp)) &&
            s_ctx == static_cast<int32_t>(sizeof(EvalContext)) &&
            s_res == static_cast<int32_t>(sizeof(SelectResult))) ? 1 : 0;
}

void init_straight_windows(int32_t mode, const uint16_t* masks, int32_t count) {
    if (mode < 0 || mode >= 4) return;
    if (count < 0) count = 0;
    if (count > MAX_STRAIGHT_WINS) count = MAX_STRAIGHT_WINS;
    for (int i = 0; i < count; ++i) {
        g_straight_wins[mode][i] = masks[i];
    }
    g_straight_win_counts[mode] = count;
}

void eval_single_subset(
    const EvalContext* ctx,
    const int32_t* sub,
    int32_t sub_len,
    double* out_est,
    double* out_cons,
    int32_t* out_htype,
    int32_t* out_banned
) {
    uint8_t banned = 0;
    eval_subset_core(*ctx, sub, sub_len, *out_est, *out_cons, *out_htype, banned);
    *out_banned = static_cast<int32_t>(banned);
}

void eval_and_select(
    const EvalContext* ctx_ptr,
    const int32_t* forced,
    int32_t n_forced,
    const int32_t* rem_pool,
    int32_t n_rem,
    int32_t k_min,
    int32_t k_max,
    int32_t max_subsets,
    const double* play_cnt_lp,
    const double* log_diff,
    double sum_log_p0,
    double needed,
    double score_weight,
    SelectResult* out
) {
    const EvalContext& ctx = *ctx_ptr;
    if (max_subsets > MAX_SUBSETS) max_subsets = MAX_SUBSETS;

    CandScore cands[MAX_SUBSETS];
    int32_t n_cands = 0;
    double max_est = 0.0;
    int32_t any_unbanned = 0;
    int32_t has_win = 0;
    double best_win_key0 = -1e18;
    double best_win_key1 = -1e18;
    int32_t best_win_len = 0;
    int32_t best_win_sub[5] = {0, 0, 0, 0, 0};

    auto process_sub = [&](const int32_t* sub, int32_t sub_len) {
        double est = 0.0;
        double est_cons = 0.0;
        int32_t htype = 0;
        uint8_t banned = 0;
        eval_subset_core(ctx, sub, sub_len, est, est_cons, htype, banned);

        if (!banned) {
            any_unbanned = 1;
        }
        if (est > max_est) {
            max_est = est;
        }

        double ll = play_cnt_lp[sub_len - 1] + sum_log_p0;
        for (int j = 0; j < sub_len; ++j) {
            ll += log_diff[sub[j]];
        }

        if ((!banned) && needed > 0.0 && est_cons >= needed) {
            uint64_t sub_mask = 0;
            for (int j = 0; j < sub_len; ++j) {
                sub_mask |= (1ULL << sub[j]);
            }
            double held_bonus = 0.0;
            for (int idx = 0; idx < ctx.n_cards; ++idx) {
                const CardInfo& c = ctx.cards[idx];
                if (c.face_down || c.debuff) continue;
                if (((sub_mask >> idx) & 1ULL) == 0) {
                    if (c.is_gold_or_blue) {
                        held_bonus += 0.35;
                    }
                } else {
                    if (c.is_glass) {
                        held_bonus -= 0.25;
                    }
                }
            }
            const double wk0 = ll + held_bonus;
            const double wk1 = est_cons;
            if (wk0 > best_win_key0 || (wk0 == best_win_key0 && wk1 > best_win_key1)) {
                best_win_key0 = wk0;
                best_win_key1 = wk1;
                has_win = 1;
                best_win_len = sub_len;
                for (int j = 0; j < sub_len; ++j) {
                    best_win_sub[j] = sub[j];
                }
            }
        }

        CandScore& cs = cands[n_cands++];
        cs.ll = ll;
        cs.est = est;
        cs.banned = banned;
        cs.sub_len = static_cast<uint8_t>(sub_len);
        for (int j = 0; j < sub_len; ++j) {
            cs.sub[j] = static_cast<int8_t>(sub[j]);
        }
    };

    // Enumerate candidates in exact itertools.combinations order
    int32_t sub[5];
    for (int32_t k = k_min; k <= k_max && n_cands < max_subsets; ++k) {
        const int32_t need = k - n_forced;
        if (need < 0 || need > n_rem) continue;

        if (need == 0) {
            for (int j = 0; j < n_forced; ++j) sub[j] = forced[j];
            process_sub(sub, k);
            continue;
        }

        int32_t cidx[5];
        for (int i = 0; i < need; ++i) cidx[i] = i;

        while (n_cands < max_subsets) {
            if (n_forced == 0) {
                for (int i = 0; i < need; ++i) sub[i] = rem_pool[cidx[i]];
            } else {
                // Merge two sorted arrays: forced[0..n_forced-1] and rem_pool[cidx[0..need-1]]
                int fi = 0, ci = 0, oi = 0;
                while (fi < n_forced && ci < need) {
                    const int32_t fv = forced[fi];
                    const int32_t cv = rem_pool[cidx[ci]];
                    if (fv < cv) {
                        sub[oi++] = fv;
                        ++fi;
                    } else {
                        sub[oi++] = cv;
                        ++ci;
                    }
                }
                while (fi < n_forced) sub[oi++] = forced[fi++];
                while (ci < need) sub[oi++] = rem_pool[cidx[ci++]];
            }

            process_sub(sub, k);
            if (n_cands >= max_subsets) break;

            // Advance combination
            int i = need - 1;
            while (i >= 0 && cidx[i] == i + n_rem - need) {
                --i;
            }
            if (i < 0) break;
            ++cidx[i];
            for (int j = i + 1; j < need; ++j) {
                cidx[j] = cidx[j - 1] + 1;
            }
        }
    }

    out->max_est = max_est;
    out->n_cands = n_cands;
    out->has_win = has_win;
    out->any_unbanned = any_unbanned;
    out->win_len = best_win_len;
    for (int j = 0; j < 5; ++j) out->win_sub[j] = best_win_sub[j];

    if (n_cands == 0) {
        out->play_len = 0;
        for (int j = 0; j < 5; ++j) out->play_sub[j] = 0;
        return;
    }

    // Second pass: select best PlayHand candidate if no safe win
    if (!has_win) {
        const double log_max = std::log1p(max_est > 1.0 ? max_est : 1.0);
        const double denom = log_max > 1e-6 ? log_max : 1e-6;
        int32_t best_idx = 0;
        double best_play_val = -1e18;
        for (int32_t ci = 0; ci < n_cands; ++ci) {
            const CandScore& cs = cands[ci];
            double val;
            if (cs.banned) {
                val = cs.ll - 1e6;
            } else {
                const double rel_score = std::log1p(cs.est > 0.0 ? cs.est : 0.0) / denom;
                val = cs.ll + score_weight * rel_score;
            }
            if (val > best_play_val) {
                best_play_val = val;
                best_idx = ci;
            }
        }
        const CandScore& best = cands[best_idx];
        out->play_len = static_cast<int32_t>(best.sub_len);
        for (int j = 0; j < best.sub_len; ++j) {
            out->play_sub[j] = static_cast<int32_t>(best.sub[j]);
        }
    } else {
        out->play_len = 0;
        for (int j = 0; j < 5; ++j) out->play_sub[j] = 0;
    }
}

} // extern "C"
