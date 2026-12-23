"""Compiled cardinality-CDCL Boolean feasibility and CSR tabu local search for colgen.

This module implements an alternative final integer optimization stage to the
branch-and-cut MIP solver (see ``/context/figures/zeta_boolean_ls_vs_ip_mechanism.png``
and ``/context/figures/zeta_boolean_ls_profile.png``).
Both stages operate directly on :class:`RestrictedMaster` CSR arrays without building
an explicit quadratic conflict graph.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np

if TYPE_CHECKING:
    from .master import RestrictedMaster
    from .translate import Column


_CPP_SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline double next_f64() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline int32_t next_int(int32_t n) {
        return static_cast<int32_t>(next_u64() % static_cast<uint64_t>(n));
    }
};

// Implicit + watched-literal CDCL solver over usable column variables [0..n_vars-1]
// plus optional assumption relaxation variables [n_vars..total_vars-1].
struct CdclEngine {
    enum ReasonKind : uint8_t {
        NONE = 0,
        CLAUSE = 1,
        FLIGHT_AMO = 2,
        ROW_CAP = 3,
        UNSERVED_COL = 4,
        COL_FORBIDS_UNSERVED = 5,
    };

    struct Reason {
        ReasonKind kind = NONE;
        int32_t id = -1;
    };

    struct Clause {
        std::vector<int32_t> lits;
        int32_t lbd = 0;
        double activity = 0.0;
        bool learnt = false;
        bool deleted = false;
    };

    struct Watch {
        int32_t cid;
        int32_t blocker;
    };

    int32_t n_col_vars = 0;
    int32_t n_flights = 0;
    int32_t n_total_vars = 0;
    int32_t n_bind_rows = 0;

    // Static problem topology on usable columns (0..n_col_vars-1).
    std::vector<int32_t> col_flight;
    std::vector<std::vector<int32_t>> flight_cols;
    std::vector<std::vector<int32_t>> col_rows;
    std::vector<std::vector<int32_t>> row_cols;
    std::vector<int32_t> row_cap;
    std::vector<int32_t> flight_unserved_var;  // -1 in Phase 1, >= n_col_vars in Phase 2

    // Solver trail and variable state.
    std::vector<int8_t> assign;      // -1 undef, 0 false, 1 true
    std::vector<int8_t> phase;       // saved polarity (0/1)
    std::vector<int32_t> level;
    std::vector<Reason> reason;
    std::vector<int32_t> trail;
    std::vector<int32_t> trail_lim;
    int32_t qhead = 0;

    // Dynamic flight & row load tracking strictly coupled to committed TRUE columns.
    std::vector<int32_t> flight_active_col;
    std::vector<uint8_t> col_committed;
    std::vector<int32_t> row_load;
    std::vector<std::vector<int32_t>> row_active;

    // Clauses and 2-watched literal lists indexed by literal (2*v + neg).
    std::vector<Clause> clauses;
    std::vector<std::vector<Watch>> watches;

    // VSIDS binary max-heap over [0..n_total_vars-1].
    std::vector<double> activity;
    double var_inc = 1.0;
    double clause_inc = 1.0;
    std::vector<int32_t> heap;
    std::vector<int32_t> heap_pos;

    // Conflict-analysis scratch.
    std::vector<uint8_t> seen;
    std::vector<int32_t> lbd_mark;
    int32_t lbd_stamp = 0;
    int64_t conflicts = 0;
    int64_t propagations = 0;

    void init_vars(int32_t col_vars, int32_t flights, int32_t extra_vars) {
        n_col_vars = col_vars;
        n_flights = flights;
        n_total_vars = col_vars + extra_vars;
        assign.assign(n_total_vars, -1);
        phase.assign(n_total_vars, 0);
        level.assign(n_total_vars, -1);
        reason.assign(n_total_vars, Reason{NONE, -1});
        col_committed.assign(n_col_vars, 0);
        flight_active_col.assign(n_flights, -1);
        watches.assign(2 * n_total_vars, {});
        activity.assign(n_total_vars, 0.0);
        seen.assign(n_total_vars, 0);
        lbd_mark.assign(n_total_vars + 16, 0);
        heap.clear();
        heap_pos.assign(n_total_vars, -1);
    }

    void resize_total_vars(int32_t new_total) {
        if (new_total <= n_total_vars) return;
        assign.resize(new_total, -1);
        phase.resize(new_total, 0);
        level.resize(new_total, -1);
        reason.resize(new_total, Reason{NONE, -1});
        watches.resize(2 * new_total);
        activity.resize(new_total, 0.0);
        seen.resize(new_total, 0);
        heap_pos.resize(new_total, -1);
        for (int32_t v = n_total_vars; v < new_total; ++v) {
            heap_insert(v);
        }
        n_total_vars = new_total;
        if (static_cast<int32_t>(lbd_mark.size()) < n_total_vars + 16) {
            lbd_mark.resize(n_total_vars + 16, 0);
        }
    }

    inline int32_t dlevel() const { return static_cast<int32_t>(trail_lim.size()); }

    inline int8_t lit_val(int32_t lit) const {
        int8_t v = assign[lit >> 1];
        if (v < 0) return -1;
        return static_cast<int8_t>(v ^ (lit & 1));
    }

    inline bool heap_gt(int32_t a, int32_t b) const {
        if (activity[a] != activity[b]) return activity[a] > activity[b];
        return a < b;
    }

    void heap_up(int32_t idx) {
        int32_t v = heap[idx];
        while (idx > 0) {
            int32_t p = (idx - 1) >> 1;
            if (!heap_gt(v, heap[p])) break;
            heap[idx] = heap[p];
            heap_pos[heap[idx]] = idx;
            idx = p;
        }
        heap[idx] = v;
        heap_pos[v] = idx;
    }

    void heap_down(int32_t idx) {
        int32_t v = heap[idx];
        int32_t n = static_cast<int32_t>(heap.size());
        while (true) {
            int32_t left = (idx << 1) + 1;
            if (left >= n) break;
            int32_t best = left;
            int32_t right = left + 1;
            if (right < n && heap_gt(heap[right], heap[left])) best = right;
            if (!heap_gt(heap[best], v)) break;
            heap[idx] = heap[best];
            heap_pos[heap[idx]] = idx;
            idx = best;
        }
        heap[idx] = v;
        heap_pos[v] = idx;
    }

    void heap_insert(int32_t v) {
        if (heap_pos[v] >= 0) return;
        int32_t idx = static_cast<int32_t>(heap.size());
        heap.push_back(v);
        heap_pos[v] = idx;
        heap_up(idx);
    }

    int32_t heap_pop() {
        int32_t top = heap[0];
        heap_pos[top] = -1;
        int32_t last = heap.back();
        heap.pop_back();
        if (!heap.empty()) {
            heap[0] = last;
            heap_pos[last] = 0;
            heap_down(0);
        }
        return top;
    }

    void bump_var(int32_t v) {
        activity[v] += var_inc;
        if (activity[v] > 1e100) {
            for (double& a : activity) a *= 1e-100;
            var_inc *= 1e-100;
        }
        if (heap_pos[v] >= 0) heap_up(heap_pos[v]);
    }

    void build_heap() {
        heap.clear();
        std::fill(heap_pos.begin(), heap_pos.end(), -1);
        for (int32_t v = 0; v < n_total_vars; ++v) {
            if (assign[v] < 0) heap_insert(v);
        }
    }

    inline bool enqueue(int32_t lit, Reason r) {
        int8_t cur = lit_val(lit);
        if (cur >= 0) return cur == 1;
        int32_t v = lit >> 1;
        assign[v] = static_cast<int8_t>(1 ^ (lit & 1));
        level[v] = dlevel();
        reason[v] = r;
        trail.push_back(lit);
        return true;
    }

    bool add_clause(std::vector<int32_t> lits, bool learnt = false, int32_t lbd = 0) {
        if (!learnt) {
            std::sort(lits.begin(), lits.end());
            int32_t w = 0;
            for (int32_t i = 0; i < static_cast<int32_t>(lits.size()); ++i) {
                int32_t lit = lits[i];
                if (lit_val(lit) == 1) return true;
                if (lit_val(lit) == 0) continue;
                if (w > 0 && lits[w - 1] == (lit ^ 1)) return true;
                if (w == 0 || lits[w - 1] != lit) lits[w++] = lit;
            }
            lits.resize(w);
        }
        if (lits.empty()) return false;
        if (lits.size() == 1) return enqueue(lits[0], Reason{NONE, -1});
        int32_t cid = static_cast<int32_t>(clauses.size());
        Clause c;
        c.lits = std::move(lits);
        c.lbd = lbd;
        c.learnt = learnt;
        watches[c.lits[0] ^ 1].push_back(Watch{cid, c.lits[1]});
        watches[c.lits[1] ^ 1].push_back(Watch{cid, c.lits[0]});
        clauses.push_back(std::move(c));
        return true;
    }

    void cancel_until(int32_t target_level) {
        while (dlevel() > target_level) {
            int32_t cut = trail_lim.back();
            trail_lim.pop_back();
            for (int32_t i = static_cast<int32_t>(trail.size()) - 1; i >= cut; --i) {
                int32_t lit = trail[i];
                int32_t v = lit >> 1;
                if (v < n_col_vars && col_committed[v]) {
                    col_committed[v] = 0;
                    flight_active_col[col_flight[v]] = -1;
                    for (int32_t r : col_rows[v]) {
                        --row_load[r];
                        row_active[r].pop_back();
                    }
                }
                phase[v] = assign[v];
                assign[v] = -1;
                level[v] = -1;
                reason[v] = Reason{NONE, -1};
                heap_insert(v);
            }
            trail.resize(cut);
        }
        qhead = static_cast<int32_t>(trail.size());
    }

    int32_t propagate(std::vector<int32_t>& conflict_lits) {
        conflict_lits.clear();
        while (qhead < static_cast<int32_t>(trail.size())) {
            int32_t p = trail[qhead++];
            ++propagations;

            // 1) Explicit watched clauses (watched on falsification of lit, i.e., trail literal p).
            auto& ws = watches[p];
            size_t wi = 0, wj = 0;
            while (wi < ws.size()) {
                Watch w = ws[wi++];
                if (lit_val(w.blocker) == 1) {
                    ws[wj++] = w;
                    continue;
                }
                Clause& c = clauses[w.cid];
                if (c.deleted) continue;
                int32_t false_lit = p ^ 1;
                if (c.lits[0] == false_lit) {
                    std::swap(c.lits[0], c.lits[1]);
                }
                int32_t first = c.lits[0];
                if (first != w.blocker && lit_val(first) == 1) {
                    ws[wj++] = Watch{w.cid, first};
                    continue;
                }
                bool moved = false;
                for (size_t k = 2; k < c.lits.size(); ++k) {
                    if (lit_val(c.lits[k]) != 0) {
                        c.lits[1] = c.lits[k];
                        c.lits[k] = false_lit;
                        watches[c.lits[1] ^ 1].push_back(Watch{w.cid, first});
                        moved = true;
                        break;
                    }
                }
                if (moved) continue;
                ws[wj++] = w;
                if (lit_val(first) == 0) {
                    while (wi < ws.size()) ws[wj++] = ws[wi++];
                    ws.resize(wj);
                    conflict_lits = c.lits;
                    return w.cid;
                }
                enqueue(first, Reason{CLAUSE, w.cid});
            }
            ws.resize(wj);

            // 2) Implicit AMO & row-capacity propagation for TRUE columns / unserved vars.
            if ((p & 1) == 0) {
                int32_t v = p >> 1;
                if (v < n_col_vars) {
                    int32_t f = col_flight[v];
                    int32_t act = flight_active_col[f];
                    if (act >= 0 && act != v) {
                        conflict_lits = {(act << 1) | 1, (v << 1) | 1};
                        return -2;
                    }
                    int32_t uvar = flight_unserved_var[f];
                    if (uvar >= 0 && assign[uvar] == 1) {
                        conflict_lits = {(uvar << 1) | 1, (v << 1) | 1};
                        return -2;
                    }
                    // Pre-check every claimed row before mutating any row_load so unassign stays exact.
                    for (int32_t r : col_rows[v]) {
                        if (row_load[r] >= row_cap[r]) {
                            conflict_lits.reserve(row_active[r].size() + 1);
                            for (int32_t a : row_active[r]) {
                                conflict_lits.push_back((a << 1) | 1);
                            }
                            conflict_lits.push_back((v << 1) | 1);
                            return -2;
                        }
                    }
                    // Commit TRUE column safely.
                    col_committed[v] = 1;
                    flight_active_col[f] = v;
                    for (int32_t r : col_rows[v]) {
                        ++row_load[r];
                        row_active[r].push_back(v);
                    }
                    // Propagate flight siblings -> FALSE (and u_f -> FALSE in Phase 2).
                    if (uvar >= 0 && assign[uvar] < 0) {
                        enqueue((uvar << 1) | 1, Reason{COL_FORBIDS_UNSERVED, v});
                    }
                    for (int32_t sib : flight_cols[f]) {
                        if (sib == v) continue;
                        int8_t sv = assign[sib];
                        if (sv == 0) continue;
                        if (sv == 1) {
                            conflict_lits = {(v << 1) | 1, (sib << 1) | 1};
                            return -2;
                        }
                        enqueue((sib << 1) | 1, Reason{FLIGHT_AMO, v});
                    }
                    // Propagate full capacity rows -> FALSE.
                    for (int32_t r : col_rows[v]) {
                        if (row_load[r] < row_cap[r]) continue;
                        for (int32_t sib : row_cols[r]) {
                            int8_t sv = assign[sib];
                            if (sv == 0 || (sv == 1 && col_committed[sib])) continue;
                            if (sv == 1) {
                                conflict_lits.reserve(row_active[r].size() + 1);
                                for (int32_t a : row_active[r]) {
                                    conflict_lits.push_back((a << 1) | 1);
                                }
                                conflict_lits.push_back((sib << 1) | 1);
                                return -2;
                            }
                            enqueue((sib << 1) | 1, Reason{ROW_CAP, r});
                        }
                    }
                } else if (v < n_col_vars + n_flights) {
                    int32_t f = v - n_col_vars;
                    if (flight_active_col[f] >= 0) {
                        int32_t act = flight_active_col[f];
                        conflict_lits = {(act << 1) | 1, (v << 1) | 1};
                        return -2;
                    }
                    for (int32_t sib : flight_cols[f]) {
                        int8_t sv = assign[sib];
                        if (sv == 0) continue;
                        if (sv == 1) {
                            conflict_lits = {(v << 1) | 1, (sib << 1) | 1};
                            return -2;
                        }
                        enqueue((sib << 1) | 1, Reason{UNSERVED_COL, v});
                    }
                }
            }
        }
        return -1;
    }

    template <typename Fn>
    void for_each_reason_lit(int32_t p, Fn&& fn) const {
        Reason r = reason[p >> 1];
        switch (r.kind) {
            case CLAUSE: {
                const auto& lits = clauses[r.id].lits;
                for (size_t k = 1; k < lits.size(); ++k) fn(lits[k]);
                break;
            }
            case FLIGHT_AMO:
            case UNSERVED_COL:
            case COL_FORBIDS_UNSERVED:
                fn((r.id << 1) | 1);
                break;
            case ROW_CAP:
                for (int32_t a : row_active[r.id]) fn((a << 1) | 1);
                break;
            case NONE:
                break;
        }
    }

    void analyze(int32_t conflict_cid, const std::vector<int32_t>& raw_conflict,
                 std::vector<int32_t>& out_learnt, int32_t& out_btlevel, int32_t& out_lbd) {
        out_learnt.assign(1, 0);
        if (conflict_cid >= 0) {
            clauses[conflict_cid].activity += clause_inc;
        }
        int32_t cur_lvl = dlevel();
        int32_t counter = 0;

        auto mark_lit = [&](int32_t q) {
            int32_t v = q >> 1;
            if (seen[v] || level[v] == 0) return;
            seen[v] = 1;
            bump_var(v);
            if (level[v] >= cur_lvl) {
                ++counter;
            } else {
                out_learnt.push_back(q);
            }
        };

        for (int32_t lit : raw_conflict) mark_lit(lit);

        int32_t idx = static_cast<int32_t>(trail.size()) - 1;
        int32_t p = -1;
        while (true) {
            while (!seen[trail[idx] >> 1]) --idx;
            p = trail[idx--];
            seen[p >> 1] = 0;
            --counter;
            if (counter <= 0) break;
            for_each_reason_lit(p, mark_lit);
        }
        out_learnt[0] = p ^ 1;

        // Clear seen marks from non-UIP literals and collect levels for LBD.
        out_btlevel = 0;
        int32_t bt_idx = 1;
        ++lbd_stamp;
        int32_t lbd = 1;  // level of learnt[0] after backjump
        for (size_t i = 1; i < out_learnt.size(); ++i) {
            int32_t v = out_learnt[i] >> 1;
            seen[v] = 0;
            int32_t lvl = level[v];
            if (lvl > out_btlevel) {
                out_btlevel = lvl;
                bt_idx = static_cast<int32_t>(i);
            }
            if (lbd_mark[lvl] != lbd_stamp) {
                lbd_mark[lvl] = lbd_stamp;
                ++lbd;
            }
        }
        if (out_learnt.size() > 1 && bt_idx != 1) {
            std::swap(out_learnt[1], out_learnt[bt_idx]);
        }
        out_lbd = lbd;
    }

    // Assumption failure core extraction (MiniSat analyzeFinal over trail).
    void analyze_final(int32_t fail_lit, std::vector<int32_t>& out_core) {
        out_core.clear();
        out_core.push_back(fail_lit);
        if (dlevel() == 0) return;
        int32_t fv = fail_lit >> 1;
        seen[fv] = 1;
        for (int32_t i = static_cast<int32_t>(trail.size()) - 1; i >= trail_lim[0]; --i) {
            int32_t v = trail[i] >> 1;
            if (!seen[v]) continue;
            if (reason[v].kind == NONE) {
                out_core.push_back(trail[i] ^ 1);
            } else {
                for_each_reason_lit(trail[i], [&](int32_t q) {
                    int32_t vq = q >> 1;
                    if (level[vq] > 0) seen[vq] = 1;
                });
            }
            seen[v] = 0;
        }
        seen[fv] = 0;
    }

    void reduce_db() {
        std::vector<int32_t> candidates;
        candidates.reserve(clauses.size());
        for (int32_t i = 0; i < static_cast<int32_t>(clauses.size()); ++i) {
            const Clause& c = clauses[i];
            if (c.learnt && !c.deleted && c.lbd > 2 && c.lits.size() > 2) {
                candidates.push_back(i);
            }
        }
        if (candidates.size() < 4000) return;
        size_t keep = candidates.size() / 2;
        std::nth_element(candidates.begin(), candidates.begin() + keep, candidates.end(),
                         [&](int32_t a, int32_t b) { return clauses[a].activity < clauses[b].activity; });
        std::vector<uint8_t> is_locked(clauses.size(), 0);
        for (int32_t lit : trail) {
            Reason r = reason[lit >> 1];
            if (r.kind == CLAUSE) is_locked[r.id] = 1;
        }
        for (size_t i = 0; i < keep; ++i) {
            int32_t cid = candidates[i];
            if (!is_locked[cid]) clauses[cid].deleted = true;
        }
        // Compact watch lists in one pass.
        for (auto& ws : watches) {
            size_t j = 0;
            for (size_t i = 0; i < ws.size(); ++i) {
                if (!clauses[ws[i].cid].deleted) ws[j++] = ws[i];
            }
            ws.resize(j);
        }
    }

    static uint32_t luby(uint32_t x) {
        uint32_t size = 1, seq = 0;
        while (size < x + 1) {
            ++seq;
            size = 2 * size + 1;
        }
        while (size - 1 != x) {
            size = (size - 1) >> 1;
            --seq;
            x = x % size;
        }
        return 1U << seq;
    }

    // status: 1 SAT, 0 UNSAT, -1 ASSUMP_UNSAT (core in out_core), 2 TIMEOUT
    int32_t solve(const std::vector<int32_t>& assumptions, Clock::time_point deadline,
                  std::vector<int32_t>& out_core) {
        out_core.clear();
        std::vector<int32_t> conflict_lits;
        std::vector<int32_t> learnt;
        int64_t next_reduce = 8000;
        uint32_t restart_idx = 0;
        int64_t restart_limit = 100;
        int64_t conflicts_since_restart = 0;

        while (true) {
            int32_t cid = propagate(conflict_lits);
            if (cid != -1) {
                ++conflicts;
                ++conflicts_since_restart;
                if (dlevel() == 0) return 0;
                int32_t bt_lvl = 0, lbd = 0;
                analyze(cid, conflict_lits, learnt, bt_lvl, lbd);
                cancel_until(bt_lvl);
                if (learnt.size() == 1) {
                    if (!enqueue(learnt[0], Reason{NONE, -1})) return 0;
                } else {
                    int32_t new_cid = static_cast<int32_t>(clauses.size());
                    Clause c;
                    c.lits = std::move(learnt);
                    c.lbd = lbd;
                    c.learnt = true;
                    c.activity = clause_inc;
                    watches[c.lits[0] ^ 1].push_back(Watch{new_cid, c.lits[1]});
                    watches[c.lits[1] ^ 1].push_back(Watch{new_cid, c.lits[0]});
                    int32_t unit_lit = c.lits[0];
                    clauses.push_back(std::move(c));
                    enqueue(unit_lit, Reason{CLAUSE, new_cid});
                }
                var_inc *= (1.0 / 0.95);
                clause_inc *= (1.0 / 0.999);
                if (conflicts >= next_reduce && dlevel() == 0) {
                    reduce_db();
                    next_reduce = conflicts + 6000;
                }
                if (conflicts_since_restart >= restart_limit) {
                    cancel_until(0);
                    ++restart_idx;
                    restart_limit = static_cast<int64_t>(luby(restart_idx)) * 100;
                    conflicts_since_restart = 0;
                    if (conflicts >= next_reduce) {
                        reduce_db();
                        next_reduce = conflicts + 6000;
                    }
                    if (Clock::now() >= deadline) return 2;
                }
                continue;
            }

            if (Clock::now() >= deadline) return 2;

            // Next decision: assumptions first, then VSIDS.
            int32_t next_lit = -1;
            while (dlevel() < static_cast<int32_t>(assumptions.size())) {
                int32_t alit = assumptions[dlevel()];
                int8_t av = lit_val(alit);
                if (av == 1) {
                    trail_lim.push_back(static_cast<int32_t>(trail.size()));
                } else if (av == 0) {
                    analyze_final(alit ^ 1, out_core);
                    cancel_until(0);
                    return -1;
                } else {
                    next_lit = alit;
                    break;
                }
            }
            if (next_lit < 0) {
                while (!heap.empty()) {
                    int32_t v = heap_pop();
                    if (assign[v] < 0) {
                        next_lit = (v << 1) | (1 ^ phase[v]);
                        break;
                    }
                }
                if (next_lit < 0) {
                    return 1;
                }
            }
            trail_lim.push_back(static_cast<int32_t>(trail.size()));
            enqueue(next_lit, Reason{NONE, -1});
        }
    }
};

// Dynamic totalizer supporting lazy upper-bound increments (exact OLL cardinality constraint).
struct Totalizer {
    struct Node {
        std::vector<int32_t> outs;
        int32_t left = -1;
        int32_t right = -1;
        int32_t max_sum = 0;
        int32_t built_k = 0;
    };
    std::vector<Node> nodes;
    int32_t root = -1;

    int32_t build_tree(const std::vector<int32_t>& lits, int32_t lo, int32_t hi, CdclEngine& s) {
        int32_t nid = static_cast<int32_t>(nodes.size());
        nodes.emplace_back();
        if (hi - lo == 1) {
            nodes[nid].outs.push_back(lits[lo]);
            nodes[nid].max_sum = 1;
            nodes[nid].built_k = 1;
            return nid;
        }
        int32_t mid = lo + (hi - lo) / 2;
        int32_t left_id = build_tree(lits, lo, mid, s);
        int32_t right_id = build_tree(lits, mid, hi, s);
        nodes[nid].left = left_id;
        nodes[nid].right = right_id;
        nodes[nid].max_sum = nodes[left_id].max_sum + nodes[right_id].max_sum;
        (void)s;
        return nid;
    }

    int32_t ensure_output(int32_t nid, int32_t k, CdclEngine& s) {
        if (k <= nodes[nid].built_k) return nodes[nid].outs[k - 1];
        Node& nd = nodes[nid];
        int32_t left_id = nd.left;
        int32_t right_id = nd.right;
        int32_t old_o = nd.built_k;
        int32_t old_l = nodes[left_id].built_k;
        int32_t old_r = nodes[right_id].built_k;
        int32_t left_max = std::min(k, nodes[left_id].max_sum);
        int32_t right_max = std::min(k, nodes[right_id].max_sum);
        for (int32_t a = 1; a <= left_max; ++a) ensure_output(left_id, a, s);
        for (int32_t b = 1; b <= right_max; ++b) ensure_output(right_id, b, s);
        while (nd.built_k < k && nd.built_k < nd.max_sum) {
            int32_t new_v = s.n_total_vars;
            s.resize_total_vars(new_v + 1);
            nd.outs.push_back(new_v << 1);
            nd.built_k = static_cast<int32_t>(nd.outs.size());
        }
        int32_t l_sz = nodes[left_id].built_k;
        int32_t r_sz = nodes[right_id].built_k;
        int32_t o_sz = nd.built_k;
        for (int32_t a = 0; a <= l_sz; ++a) {
            for (int32_t b = 0; b <= r_sz; ++b) {
                int32_t sum = a + b;
                if (sum <= 0 || sum > o_sz) continue;
                if (a <= old_l && b <= old_r && sum <= old_o) continue;
                std::vector<int32_t> cl;
                if (a > 0) cl.push_back(nodes[left_id].outs[a - 1] ^ 1);
                if (b > 0) cl.push_back(nodes[right_id].outs[b - 1] ^ 1);
                cl.push_back(nd.outs[sum - 1]);
                s.add_clause(std::move(cl));
            }
        }
        return nd.outs[k - 1];
    }
};

}  // namespace

extern "C" int32_t cdcl_solve_csr(
    int32_t n_flights,
    int32_t n_cols,
    int32_t n_rows,
    const int32_t* csr_offsets,
    const int32_t* csr_indices,
    const int32_t* col_flight,
    const int32_t* rem_cap,
    const double* col_delay,
    const uint8_t* col_usable,
    const uint8_t* col_warm,
    const double* col_lp_x,
    double total_budget_s,
    double M_penalty,
    int32_t* out_flight_col,
    int32_t* out_served,
    double* out_cost,
    double* out_phase1_s,
    int64_t* out_conflicts
) {
    auto t0 = Clock::now();
    *out_conflicts = 0;
    std::fill(out_flight_col, out_flight_col + n_flights, -1);

    // 1) Collect usable columns and map to dense CDCL column indices.
    std::vector<int32_t> dense_to_orig;
    dense_to_orig.reserve(n_cols);
    std::vector<int32_t> orig_to_dense(n_cols, -1);
    std::vector<int32_t> usable_row_deg(n_rows, 0);
    std::vector<std::vector<int32_t>> flight_dense(n_flights);

    for (int32_t c = 0; c < n_cols; ++c) {
        if (!col_usable[c]) continue;
        int32_t d = static_cast<int32_t>(dense_to_orig.size());
        dense_to_orig.push_back(c);
        orig_to_dense[c] = d;
        flight_dense[col_flight[c]].push_back(d);
        for (int32_t k = csr_offsets[c]; k < csr_offsets[c + 1]; ++k) {
            ++usable_row_deg[csr_indices[k]];
        }
    }

    int32_t n_cov = 0;
    std::vector<int32_t> flight_to_cov(n_flights, -1);
    for (int32_t f = 0; f < n_flights; ++f) {
        if (!flight_dense[f].empty()) flight_to_cov[f] = n_cov++;
    }
    int32_t n_col_vars = static_cast<int32_t>(dense_to_orig.size());
    if (n_col_vars == 0 || n_cov == 0) {
        *out_served = 0;
        *out_cost = static_cast<double>(n_flights) * M_penalty;
        *out_phase1_s = elapsed_s(t0);
        return 1;
    }

    // Count distinct usable flights touching each row (intra-flight overlaps can never violate cap >= 1).
    std::vector<int32_t> row_last_f(n_rows, -1);
    std::vector<int32_t> usable_row_flights(n_rows, 0);
    for (int32_t f = 0; f < n_flights; ++f) {
        for (int32_t d : flight_dense[f]) {
            int32_t orig = dense_to_orig[d];
            for (int32_t k = csr_offsets[orig]; k < csr_offsets[orig + 1]; ++k) {
                int32_t r = csr_indices[k];
                if (row_last_f[r] != f) {
                    row_last_f[r] = f;
                    ++usable_row_flights[r];
                }
            }
        }
    }

    // Bindable rows: both usable degree and distinct flight count exceed remaining capacity (>= 1).
    std::vector<int32_t> row_map(n_rows, -1);
    std::vector<int32_t> bind_caps;
    for (int32_t r = 0; r < n_rows; ++r) {
        if (rem_cap[r] >= 1 && usable_row_deg[r] > rem_cap[r] && usable_row_flights[r] > rem_cap[r]) {
            row_map[r] = static_cast<int32_t>(bind_caps.size());
            bind_caps.push_back(rem_cap[r]);
        }
    }
    int32_t n_bind = static_cast<int32_t>(bind_caps.size());

    auto build_engine = [&](bool with_unserved_vars, bool& out_ok) -> CdclEngine {
        out_ok = true;
        CdclEngine eng;
        eng.init_vars(n_col_vars, n_cov, with_unserved_vars ? n_cov : 0);
        eng.n_bind_rows = n_bind;
        eng.col_flight.resize(n_col_vars);
        eng.flight_cols.resize(n_cov);
        eng.col_rows.resize(n_col_vars);
        eng.row_cols.resize(n_bind);
        eng.row_cap = bind_caps;
        eng.row_load.assign(n_bind, 0);
        eng.row_active.resize(n_bind);
        eng.flight_unserved_var.assign(n_cov, -1);
        if (with_unserved_vars) {
            for (int32_t fc = 0; fc < n_cov; ++fc) {
                eng.flight_unserved_var[fc] = n_col_vars + fc;
            }
        }
        for (int32_t d = 0; d < n_col_vars; ++d) {
            int32_t orig = dense_to_orig[d];
            int32_t fc = flight_to_cov[col_flight[orig]];
            eng.col_flight[d] = fc;
            eng.flight_cols[fc].push_back(d);
            auto& drows = eng.col_rows[d];
            for (int32_t k = csr_offsets[orig]; k < csr_offsets[orig + 1]; ++k) {
                int32_t mr = row_map[csr_indices[k]];
                if (mr >= 0) drows.push_back(mr);
            }
            if (drows.size() > 1) {
                std::sort(drows.begin(), drows.end());
                drows.erase(std::unique(drows.begin(), drows.end()), drows.end());
            }
            for (int32_t mr : drows) {
                eng.row_cols[mr].push_back(d);
            }
            double w_bonus = (!with_unserved_vars && col_warm[orig]) ? 1.0 : 0.0;
            double lp_val = col_lp_x[orig];
            double dom_bonus = 5.0 / static_cast<double>(std::max<size_t>(1, flight_dense[col_flight[orig]].size()));
            double cheap = std::max(0.0, 1.0 - col_delay[orig] / std::max(1.0, M_penalty));
            eng.phase[d] = with_unserved_vars
                ? ((col_warm[orig] || lp_val > 0.5) ? 1 : 0)
                : 1;
            eng.activity[d] = with_unserved_vars
                ? (2.0 * lp_val + dom_bonus + 0.05 * cheap)
                : (100.0 * w_bonus + 10.0 * lp_val + dom_bonus + 0.05 * cheap);
        }
        bool build_ok = true;
        for (int32_t fc = 0; fc < n_cov; ++fc) {
            std::vector<int32_t> cl;
            cl.reserve(eng.flight_cols[fc].size() + (with_unserved_vars ? 1 : 0));
            if (with_unserved_vars) {
                int32_t uv = n_col_vars + fc;
                cl.push_back(uv << 1);
                eng.phase[uv] = 0;
                eng.activity[uv] = 0.0;
            }
            for (int32_t d : eng.flight_cols[fc]) cl.push_back(d << 1);
            if (!eng.add_clause(std::move(cl))) {
                build_ok = false;
                break;
            }
        }
        if (!build_ok) {
            out_ok = false;
        }
        eng.build_heap();
        return eng;
    };

    double safe_budget = std::max(0.05, total_budget_s);
    double p1_budget = std::min(6.0, 0.25 * safe_budget);
    auto p1_deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(p1_budget));

    int32_t ret_status = 0;
    {
        bool eng1_ok = true;
        CdclEngine eng1 = build_engine(false, eng1_ok);
        std::vector<int32_t> dummy_core;
        int32_t st = eng1_ok ? eng1.solve({}, p1_deadline, dummy_core) : 0;
        *out_conflicts += eng1.conflicts;
        *out_phase1_s = elapsed_s(t0);
        if (st == 1) {
            int32_t served = 0;
            double cost = 0.0;
            for (int32_t d = 0; d < n_col_vars; ++d) {
                if (eng1.assign[d] == 1) {
                    int32_t orig = dense_to_orig[d];
                    int32_t f = col_flight[orig];
                    out_flight_col[f] = orig;
                    ++served;
                    cost += col_delay[orig];
                }
            }
            cost += static_cast<double>(n_flights - served) * M_penalty;
            *out_served = served;
            *out_cost = cost;
            return 1;
        }
        ret_status = (st == 0) ? 2 : 3;  // 2=proved UNSAT Phase 1 -> Phase 2, 3=Phase 1 timeout -> Phase 2
    }

    // Phase 2: greedy baseline first, then Trimmed Core-Guided OLL Max-Coverage.
    double rem_budget = std::max(0.05, std::min(12.0, safe_budget - elapsed_s(t0)));
    auto p2_deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(rem_budget));
    bool eng2_ok = true;
    CdclEngine eng2 = build_engine(true, eng2_ok);

    int32_t best_g_served = -1;
    double best_g_cost = std::numeric_limits<double>::max();
    std::vector<int32_t> best_g_col(n_flights, -1);
    std::vector<int32_t> order(n_col_vars);
    for (int32_t pass = 0; pass < 2; ++pass) {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            int32_t oa = dense_to_orig[a], ob = dense_to_orig[b];
            if (pass == 0 && col_warm[oa] != col_warm[ob]) return col_warm[oa] > col_warm[ob];
            if (col_lp_x[oa] != col_lp_x[ob]) return col_lp_x[oa] > col_lp_x[ob];
            return col_delay[oa] < col_delay[ob];
        });
        std::vector<int32_t> cur_load(n_bind, 0);
        std::vector<int32_t> cand_col(n_flights, -1);
        int32_t served = 0;
        double cost = 0.0;
        for (int32_t d : order) {
            int32_t orig = dense_to_orig[d];
            int32_t f = col_flight[orig];
            if (cand_col[f] >= 0) continue;
            bool ok = true;
            for (int32_t r : eng2.col_rows[d]) {
                if (cur_load[r] >= bind_caps[r]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            cand_col[f] = orig;
            for (int32_t r : eng2.col_rows[d]) ++cur_load[r];
            ++served;
            cost += col_delay[orig];
        }
        cost += static_cast<double>(n_flights - served) * M_penalty;
        if (served > best_g_served || (served == best_g_served && cost < best_g_cost - 1e-7)) {
            best_g_served = served;
            best_g_cost = cost;
            best_g_col.swap(cand_col);
        }
    }
    std::copy(best_g_col.begin(), best_g_col.end(), out_flight_col);
    *out_served = best_g_served;
    *out_cost = best_g_cost;

    std::vector<int32_t> assump;
    std::vector<int32_t> totalizer_ref(eng2.n_total_vars, -1);
    std::vector<int32_t> totalizer_k(eng2.n_total_vars, 0);
    std::vector<Totalizer> totalizers;
    for (int32_t fc = 0; fc < n_cov; ++fc) {
        assump.push_back(((n_col_vars + fc) << 1) | 1);  // prefer ¬u_f (served)
    }

    bool phase2_solved = false;
    while (eng2_ok && Clock::now() < p2_deadline) {
        std::vector<int32_t> core;
        eng2.conflicts = 0;
        int32_t st = eng2.solve(assump, p2_deadline, core);
        *out_conflicts += eng2.conflicts;
        if (st == 1) {
            std::vector<int32_t> cand(n_flights, -1);
            int32_t served = 0;
            double cost = 0.0;
            for (int32_t d = 0; d < n_col_vars; ++d) {
                if (eng2.assign[d] == 1) {
                    int32_t orig = dense_to_orig[d];
                    int32_t f = col_flight[orig];
                    cand[f] = orig;
                    ++served;
                    cost += col_delay[orig];
                }
            }
            cost += static_cast<double>(n_flights - served) * M_penalty;
            if (served > *out_served || (served == *out_served && cost < *out_cost - 1e-7)) {
                std::copy(cand.begin(), cand.end(), out_flight_col);
                *out_served = served;
                *out_cost = cost;
            }
            phase2_solved = true;
            break;
        }
        if (st != -1 || core.empty()) break;

        std::vector<uint8_t> in_core(eng2.n_total_vars, 0);
        for (int32_t alit : core) in_core[alit >> 1] = 1;

        for (int32_t trim_it = 0; trim_it < 2 && core.size() > 2 && Clock::now() < p2_deadline; ++trim_it) {
            std::vector<int32_t> sub_assump;
            sub_assump.reserve(core.size());
            for (auto it = assump.rbegin(); it != assump.rend(); ++it) {
                if (in_core[(*it) >> 1]) sub_assump.push_back(*it);
            }
            if (sub_assump.size() <= 2) break;
            std::vector<int32_t> trimmed;
            eng2.conflicts = 0;
            int32_t tst = eng2.solve(sub_assump, p2_deadline, trimmed);
            *out_conflicts += eng2.conflicts;
            if (tst == -1 && !trimmed.empty() && trimmed.size() < sub_assump.size()) {
                std::fill(in_core.begin(), in_core.end(), 0);
                for (int32_t tlit : trimmed) in_core[tlit >> 1] = 1;
                core.swap(trimmed);
            } else {
                break;
            }
        }

        std::vector<int32_t> next_assump;
        next_assump.reserve(assump.size());
        std::vector<int32_t> core_pos_lits;
        core_pos_lits.reserve(core.size());
        for (int32_t alit : assump) {
            if (in_core[alit >> 1]) {
                core_pos_lits.push_back(alit ^ 1);
            } else {
                next_assump.push_back(alit);
            }
        }
        assump.swap(next_assump);
        if (core_pos_lits.empty()) break;
        if (core_pos_lits.size() == 1) {
            if (!eng2.add_clause({core_pos_lits[0]})) break;
            continue;
        }
        if (!eng2.add_clause(core_pos_lits)) break;
        for (int32_t pos : core_pos_lits) {
            int32_t pv = pos >> 1;
            if (totalizer_ref[pv] >= 0) {
                Totalizer& tz = totalizers[totalizer_ref[pv]];
                int32_t nk = totalizer_k[pv] + 1;
                if (nk <= tz.nodes[tz.root].max_sum) {
                    int32_t o = tz.ensure_output(tz.root, nk, eng2);
                    if (static_cast<int32_t>(totalizer_ref.size()) < eng2.n_total_vars) {
                        totalizer_ref.resize(eng2.n_total_vars, -1);
                        totalizer_k.resize(eng2.n_total_vars, 0);
                    }
                    totalizer_ref[o >> 1] = totalizer_ref[pv];
                    totalizer_k[o >> 1] = nk;
                    assump.push_back(o ^ 1);
                }
            }
        }
        totalizers.emplace_back();
        int32_t tid = static_cast<int32_t>(totalizers.size()) - 1;
        Totalizer& tz = totalizers[tid];
        tz.root = tz.build_tree(core_pos_lits, 0, static_cast<int32_t>(core_pos_lits.size()), eng2);
        if (tz.nodes[tz.root].max_sum >= 2) {
            int32_t o2 = tz.ensure_output(tz.root, 2, eng2);
            if (static_cast<int32_t>(totalizer_ref.size()) < eng2.n_total_vars) {
                totalizer_ref.resize(eng2.n_total_vars, -1);
                totalizer_k.resize(eng2.n_total_vars, 0);
            }
            totalizer_ref[o2 >> 1] = tid;
            totalizer_k[o2 >> 1] = 2;
            assump.push_back(o2 ^ 1);
        }
    }

    if (phase2_solved) return ret_status;
    return 4;
}

extern "C" int32_t tabu_local_search_csr(
    int32_t n_flights,
    int32_t n_cols,
    int32_t n_rows,
    const int32_t* csr_offsets,
    const int32_t* csr_indices,
    const int32_t* col_flight,
    const int32_t* rem_cap,
    const double* col_delay,
    const uint8_t* col_usable,
    int32_t* flight_col_io,
    double M_penalty,
    double lp_cost,
    double budget_s,
    int32_t batch_trials,
    int32_t plateau_batches,
    int32_t min_batches,
    uint64_t seed,
    double* out_best_cost,
    int32_t* out_best_served,
    int32_t* out_batches_run,
    int64_t* out_trials_run,
    int32_t* out_stop_reason,
    double* out_traj_elapsed,
    double* out_traj_cost,
    int32_t max_traj_len,
    int32_t* out_traj_len
) {
    auto t0 = Clock::now();
    *out_batches_run = 0;
    *out_trials_run = 0;
    *out_stop_reason = 0;  // 0=time_limit, 1=plateau, 2=lp_optimal
    *out_traj_len = 0;

    std::vector<int32_t> dense_to_orig;
    dense_to_orig.reserve(n_cols);
    std::vector<int32_t> usable_row_deg(n_rows, 0);
    std::vector<std::vector<int32_t>> flight_cols(n_flights);
    std::vector<int32_t> u_flight;
    u_flight.reserve(n_cols);
    for (int32_t c = 0; c < n_cols; ++c) {
        if (!col_usable[c]) continue;
        int32_t d = static_cast<int32_t>(dense_to_orig.size());
        dense_to_orig.push_back(c);
        int32_t f = col_flight[c];
        u_flight.push_back(f);
        flight_cols[f].push_back(d);
        for (int32_t k = csr_offsets[c]; k < csr_offsets[c + 1]; ++k) {
            ++usable_row_deg[csr_indices[k]];
        }
    }
    int32_t n_usable = static_cast<int32_t>(dense_to_orig.size());

    // Filter out intra-flight-only rows via distinct flight counts per row.
    std::vector<int32_t> row_last_f(n_rows, -1);
    std::vector<int32_t> usable_row_flights(n_rows, 0);
    for (int32_t f = 0; f < n_flights; ++f) {
        for (int32_t d : flight_cols[f]) {
            int32_t orig = dense_to_orig[d];
            for (int32_t k = csr_offsets[orig]; k < csr_offsets[orig + 1]; ++k) {
                int32_t r = csr_indices[k];
                if (row_last_f[r] != f) {
                    row_last_f[r] = f;
                    ++usable_row_flights[r];
                }
            }
        }
    }

    int64_t cap1_pair_work = 0;
    for (int32_t r = 0; r < n_rows; ++r) {
        if (rem_cap[r] == 1 && usable_row_deg[r] > 1 && usable_row_flights[r] > 1) {
            int64_t deg = usable_row_deg[r];
            cap1_pair_work += deg * (deg - 1);
        }
    }
    bool use_adj1 = (cap1_pair_work <= 500000000LL);
    constexpr size_t kMaxAdjEdges = 45000000;

    std::vector<int32_t> row1_map(n_rows, -1);
    int32_t n_cap1 = 0;
    std::vector<int32_t> gt1_map(n_rows, -1);
    std::vector<int32_t> gt1_caps;
    for (int32_t r = 0; r < n_rows; ++r) {
        if (rem_cap[r] < 1 || usable_row_deg[r] <= rem_cap[r] || usable_row_flights[r] <= rem_cap[r]) {
            continue;
        }
        if (use_adj1 && rem_cap[r] == 1) {
            row1_map[r] = n_cap1++;
        } else {
            gt1_map[r] = static_cast<int32_t>(gt1_caps.size());
            gt1_caps.push_back(rem_cap[r]);
        }
    }
    int32_t n_gt1 = static_cast<int32_t>(gt1_caps.size());

    std::vector<double> u_cost(n_usable);
    std::vector<int32_t> orig_to_dense(n_cols, -1);
    std::vector<int32_t> u_gt1_off(n_gt1 > 0 ? (n_usable + 1) : 1, 0);
    std::vector<int32_t> u_gt1_rows;
    std::vector<int32_t> adj_off(n_cap1 > 0 ? (n_usable + 1) : 1, 0);
    std::vector<int32_t> adj_idx;
    bool adj_overflowed = false;

    {
        std::vector<std::vector<int32_t>> row1_cols(n_cap1);
        std::vector<std::vector<int32_t>> col1_rows(n_cap1 > 0 ? n_usable : 0);
        for (int32_t d = 0; d < n_usable; ++d) {
            int32_t orig = dense_to_orig[d];
            orig_to_dense[orig] = d;
            u_cost[d] = col_delay[orig];
            for (int32_t k = csr_offsets[orig]; k < csr_offsets[orig + 1]; ++k) {
                int32_t raw_r = csr_indices[k];
                if (n_cap1 > 0) {
                    int32_t r1 = row1_map[raw_r];
                    if (r1 >= 0) {
                        col1_rows[d].push_back(r1);
                        row1_cols[r1].push_back(d);
                    }
                }
                if (n_gt1 > 0) {
                    int32_t gr = gt1_map[raw_r];
                    if (gr >= 0) u_gt1_rows.push_back(gr);
                }
            }
            if (n_gt1 > 0) {
                if (u_gt1_rows.size() > static_cast<size_t>(u_gt1_off[d] + 1)) {
                    auto start_it = u_gt1_rows.begin() + u_gt1_off[d];
                    std::sort(start_it, u_gt1_rows.end());
                    u_gt1_rows.erase(std::unique(start_it, u_gt1_rows.end()), u_gt1_rows.end());
                }
                u_gt1_off[d + 1] = static_cast<int32_t>(u_gt1_rows.size());
            }
        }
        if (n_cap1 > 0) {
            std::vector<int32_t> stamp(n_usable, -1);
            for (int32_t d = 0; d < n_usable && !adj_overflowed; ++d) {
                int32_t fd = u_flight[d];
                for (int32_t r1 : col1_rows[d]) {
                    for (int32_t d2 : row1_cols[r1]) {
                        if (u_flight[d2] != fd && stamp[d2] != d) {
                            stamp[d2] = d;
                            adj_idx.push_back(d2);
                            if (adj_idx.size() > kMaxAdjEdges) {
                                adj_overflowed = true;
                                break;
                            }
                        }
                    }
                    if (adj_overflowed) break;
                }
                adj_off[d + 1] = static_cast<int32_t>(adj_idx.size());
            }
        }
    }
    if (adj_overflowed) {
        adj_idx.clear();
        adj_idx.shrink_to_fit();
        adj_off.assign(1, 0);
        n_cap1 = 0;
        gt1_map.assign(n_rows, -1);
        gt1_caps.clear();
        for (int32_t r = 0; r < n_rows; ++r) {
            if (rem_cap[r] >= 1 && usable_row_deg[r] > rem_cap[r] && usable_row_flights[r] > rem_cap[r]) {
                gt1_map[r] = static_cast<int32_t>(gt1_caps.size());
                gt1_caps.push_back(rem_cap[r]);
            }
        }
        n_gt1 = static_cast<int32_t>(gt1_caps.size());
        u_gt1_off.assign(n_gt1 > 0 ? (n_usable + 1) : 1, 0);
        u_gt1_rows.clear();
        for (int32_t d = 0; d < n_usable; ++d) {
            int32_t orig = dense_to_orig[d];
            for (int32_t k = csr_offsets[orig]; k < csr_offsets[orig + 1]; ++k) {
                int32_t gr = gt1_map[csr_indices[k]];
                if (gr >= 0) u_gt1_rows.push_back(gr);
            }
            if (n_gt1 > 0 && u_gt1_rows.size() > static_cast<size_t>(u_gt1_off[d] + 1)) {
                auto start_it = u_gt1_rows.begin() + u_gt1_off[d];
                std::sort(start_it, u_gt1_rows.end());
                u_gt1_rows.erase(std::unique(start_it, u_gt1_rows.end()), u_gt1_rows.end());
            }
            if (n_gt1 > 0) u_gt1_off[d + 1] = static_cast<int32_t>(u_gt1_rows.size());
        }
    }

    std::vector<int32_t> occ1(n_usable, 0);
    std::vector<int32_t> gt1_load(n_gt1, 0);
    int64_t pair_conflicts1 = 0;
    int64_t total_overload_gt1 = 0;

    auto add_cap1 = [&](int32_t d) {
        if (n_cap1 <= 0) return;
        pair_conflicts1 += occ1[d];
        for (int32_t k = adj_off[d]; k < adj_off[d + 1]; ++k) {
            ++occ1[adj_idx[k]];
        }
    };
    auto remove_cap1 = [&](int32_t d) {
        if (n_cap1 <= 0) return;
        pair_conflicts1 -= occ1[d];
        for (int32_t k = adj_off[d]; k < adj_off[d + 1]; ++k) {
            --occ1[adj_idx[k]];
        }
    };
    auto add_gt1 = [&](int32_t d) {
        if (n_gt1 <= 0) return;
        for (int32_t k = u_gt1_off[d]; k < u_gt1_off[d + 1]; ++k) {
            int32_t r = u_gt1_rows[k];
            if (++gt1_load[r] > gt1_caps[r]) ++total_overload_gt1;
        }
    };
    auto remove_gt1 = [&](int32_t d) {
        if (n_gt1 <= 0) return;
        for (int32_t k = u_gt1_off[d]; k < u_gt1_off[d + 1]; ++k) {
            int32_t r = u_gt1_rows[k];
            if (--gt1_load[r] >= gt1_caps[r]) --total_overload_gt1;
        }
    };
    auto ov_gt1_cand = [&](int32_t j) -> int32_t {
        if (n_gt1 <= 0) return 0;
        int32_t ov = 0;
        for (int32_t k = u_gt1_off[j]; k < u_gt1_off[j + 1]; ++k) {
            int32_t r = u_gt1_rows[k];
            if (gt1_load[r] >= gt1_caps[r]) ++ov;
        }
        return ov;
    };

    std::vector<int32_t> best(n_flights, -1);
    std::vector<int32_t> x(n_flights, -1);
    double best_cost = 0.0;
    int32_t best_served = 0;
    for (int32_t f = 0; f < n_flights; ++f) {
        int32_t orig = flight_col_io[f];
        if (orig >= 0) {
            int32_t d = orig_to_dense[orig];
            if (d >= 0) {
                best[f] = d;
                x[f] = d;
                best_cost += u_cost[d];
                ++best_served;
                add_cap1(d);
                add_gt1(d);
            }
        }
    }
    best_cost += static_cast<double>(n_flights - best_served) * M_penalty;
    if (pair_conflicts1 > 0 || total_overload_gt1 > 0) return -1;

    // Sort per-flight routes ascending by delay for tie-breaking and greedy re-insertion.
    for (int32_t f = 0; f < n_flights; ++f) {
        if (flight_cols[f].size() > 1) {
            std::sort(flight_cols[f].begin(), flight_cols[f].end(),
                      [&](int32_t a, int32_t b) { return u_cost[a] < u_cost[b]; });
        }
    }

    std::vector<int32_t> multi_flights;
    std::vector<int32_t> coverable_flights;
    for (int32_t f = 0; f < n_flights; ++f) {
        if (!flight_cols[f].empty()) {
            coverable_flights.push_back(f);
        }
        if (flight_cols[f].size() > 1 || (!flight_cols[f].empty() && best[f] < 0)) {
            multi_flights.push_back(f);
        }
    }
    if (multi_flights.empty() || budget_s <= 0.0) {
        *out_best_cost = best_cost;
        *out_best_served = best_served;
        return 0;
    }

    auto deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(budget_s));
    std::vector<int32_t> tabu(n_usable, 0);
    XorShift64 rng(seed);
    int64_t global_iter = 0;
    int32_t stale_batches = 0;
    int32_t total_served = best_served;
    double total_cost = best_cost;
    int32_t n_multi = static_cast<int32_t>(multi_flights.size());
    int32_t n_cov_f = static_cast<int32_t>(coverable_flights.size());
    int32_t overload_streak = 0;
    int32_t last_f = -1;

    auto sync_to_best = [&]() {
        if (n_cap1 > 0) std::fill(occ1.begin(), occ1.end(), 0);
        if (n_gt1 > 0) std::fill(gt1_load.begin(), gt1_load.end(), 0);
        pair_conflicts1 = 0;
        total_overload_gt1 = 0;
        total_cost = 0.0;
        total_served = 0;
        overload_streak = 0;
        last_f = -1;
        x = best;
        for (int32_t f = 0; f < n_flights; ++f) {
            int32_t d = x[f];
            if (d >= 0) {
                ++total_served;
                total_cost += u_cost[d];
                add_cap1(d);
                add_gt1(d);
            }
        }
        total_cost += static_cast<double>(n_flights - total_served) * M_penalty;
    };

    // Feasible (1,1) / (1,2) plateau service augmenter when partial service exists.
    std::vector<int32_t> ins_tabu(n_flights, -1);
    std::vector<int32_t> lns_mark(n_flights, 0);
    int32_t lns_stamp = 0;
    auto augment_service = [&](double sub_budget_s, int32_t max_steps) {
        if (best_served >= n_cov_f || n_cov_f == 0 || sub_budget_s <= 0.0) return;
        auto aug_deadline = std::min(
            deadline,
            Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(sub_budget_s))
        );
        if (Clock::now() >= aug_deadline) return;

        sync_to_best();
        std::vector<int32_t> unserved_f;
        unserved_f.reserve(static_cast<size_t>(n_cov_f - total_served + 16));
        auto rebuild_unserved = [&]() {
            unserved_f.clear();
            for (int32_t uf : coverable_flights) {
                if (x[uf] < 0) unserved_f.push_back(uf);
            }
        };
        auto fill_zero_conflict = [&]() -> bool {
            bool any_added = false;
            size_t ui = 0;
            while (ui < unserved_f.size()) {
                int32_t wf = unserved_f[ui];
                if (x[wf] >= 0) {
                    unserved_f[ui] = unserved_f.back();
                    unserved_f.pop_back();
                    continue;
                }
                bool inserted = false;
                for (int32_t j : flight_cols[wf]) {
                    if ((n_cap1 == 0 || occ1[j] == 0) && ov_gt1_cand(j) == 0) {
                        x[wf] = j;
                        add_cap1(j);
                        add_gt1(j);
                        ++total_served;
                        total_cost += u_cost[j] - M_penalty;
                        unserved_f[ui] = unserved_f.back();
                        unserved_f.pop_back();
                        inserted = true;
                        any_added = true;
                        break;
                    }
                }
                if (!inserted) ++ui;
            }
            if (any_added && pair_conflicts1 == 0 && total_overload_gt1 == 0 &&
                (total_served > best_served || (total_served == best_served && total_cost < best_cost - 1e-7))) {
                best_cost = total_cost;
                best_served = total_served;
                best = x;
            }
            return any_added;
        };

        std::fill(ins_tabu.begin(), ins_tabu.end(), -1);
        rebuild_unserved();
        fill_zero_conflict();
        if (best_served >= n_cov_f || n_cap1 == 0 || unserved_f.empty()) {
            sync_to_best();
            return;
        }

        int32_t last_improve_step = 0;
        int32_t drop_deadline_step = -1;
        int32_t chain_u = -1;
        int32_t v_buf[3];
        for (int32_t step = 0; step < max_steps; ++step) {
            if ((step & 255) == 0 && Clock::now() >= aug_deadline) break;
            if (best_served >= n_cov_f || unserved_f.empty()) break;

            if (total_served < best_served && step >= drop_deadline_step) {
                sync_to_best();
                rebuild_unserved();
                chain_u = -1;
                if (unserved_f.empty()) break;
            } else if (total_served == best_served && (step - last_improve_step) >= 2500) {
                sync_to_best();
                rebuild_unserved();
                chain_u = -1;
                last_improve_step = step;
                if (unserved_f.empty()) break;
            }

            if (step == 0 || total_served < best_served || (step & 7) == 0) {
                if (fill_zero_conflict()) {
                    last_improve_step = step;
                    chain_u = -1;
                    if (best_served >= n_cov_f || unserved_f.empty()) break;
                }
            }

            size_t uidx = unserved_f.size();
            if (chain_u >= 0 && x[chain_u] < 0 && rng.next_f64() < 0.80) {
                for (size_t k = 0; k < unserved_f.size(); ++k) {
                    if (unserved_f[k] == chain_u) {
                        uidx = k;
                        break;
                    }
                }
            }
            if (uidx >= unserved_f.size()) {
                uidx = static_cast<size_t>(rng.next_int(static_cast<int32_t>(unserved_f.size())));
            }
            int32_t u = unserved_f[uidx];
            if (x[u] >= 0) {
                chain_u = -1;
                continue;
            }

            int32_t n_cols_u = static_cast<int32_t>(flight_cols[u].size());
            if (n_cols_u == 0) {
                chain_u = -1;
                continue;
            }
            int32_t cstart = rng.next_int(n_cols_u);

            int32_t best_11_j = -1;
            int32_t best_11_v = -1;
            double best_11_score = std::numeric_limits<double>::max();
            int32_t found_11 = 0;
            int32_t best_12_j = -1;
            int32_t best_12_v1 = -1;
            int32_t best_12_v2 = -1;
            double best_12_score = std::numeric_limits<double>::max();

            for (int32_t ck = 0; ck < n_cols_u; ++ck) {
                int32_t j_u = flight_cols[u][(cstart + ck) % n_cols_u];
                int32_t o1 = occ1[j_u];
                if (o1 == 0 || o1 > 2) continue;
                if (ov_gt1_cand(j_u) > 0) continue;

                ++lns_stamp;
                int32_t vc = 0;
                for (int32_t ak = adj_off[j_u]; ak < adj_off[j_u + 1]; ++ak) {
                    int32_t nb = adj_idx[ak];
                    int32_t g = u_flight[nb];
                    if (x[g] == nb && lns_mark[g] != lns_stamp) {
                        lns_mark[g] = lns_stamp;
                        v_buf[vc++] = g;
                        if (vc >= o1) break;
                    }
                }
                if (vc != o1) continue;

                if (o1 == 1) {
                    int32_t v = v_buf[0];
                    if (ins_tabu[v] > step && rng.next_f64() >= 0.05) continue;
                    double sc = rng.next_f64() * 25.0 + 0.05 * (u_cost[j_u] - u_cost[x[v]]);
                    if (sc < best_11_score) {
                        best_11_score = sc;
                        best_11_j = j_u;
                        best_11_v = v;
                    }
                    if (++found_11 >= 3) break;
                } else if (total_served >= best_served && best_11_j < 0) {
                    int32_t v1 = v_buf[0], v2 = v_buf[1];
                    if ((ins_tabu[v1] > step || ins_tabu[v2] > step) && rng.next_f64() >= 0.05) continue;
                    double sc = rng.next_f64() * 25.0 + 0.05 * (u_cost[j_u] - u_cost[x[v1]] - u_cost[x[v2]]);
                    if (sc < best_12_score) {
                        best_12_score = sc;
                        best_12_j = j_u;
                        best_12_v1 = v1;
                        best_12_v2 = v2;
                    }
                }
            }

            if (best_11_j >= 0) {
                int32_t v = best_11_v;
                int32_t old_v = x[v];
                remove_cap1(old_v);
                remove_gt1(old_v);
                x[v] = -1;
                total_cost += M_penalty - u_cost[old_v];
                --total_served;

                x[u] = best_11_j;
                add_cap1(best_11_j);
                add_gt1(best_11_j);
                total_cost += u_cost[best_11_j] - M_penalty;
                ++total_served;

                unserved_f[uidx] = v;
                ins_tabu[u] = step + 6 + rng.next_int(10);
                chain_u = v;

                if (total_overload_gt1 == 0 && pair_conflicts1 == 0 &&
                    (total_served > best_served ||
                     (total_served == best_served && total_cost < best_cost - 1e-7))) {
                    best_cost = total_cost;
                    best_served = total_served;
                    best = x;
                    last_improve_step = step;
                }
                if (fill_zero_conflict()) {
                    last_improve_step = step;
                    chain_u = -1;
                }
            } else if (best_12_j >= 0 && total_served >= best_served && rng.next_f64() < 0.25) {
                int32_t v1 = best_12_v1, v2 = best_12_v2;
                int32_t od1 = x[v1], od2 = x[v2];
                remove_cap1(od1);
                remove_gt1(od1);
                x[v1] = -1;
                total_cost += M_penalty - u_cost[od1];
                --total_served;

                remove_cap1(od2);
                remove_gt1(od2);
                x[v2] = -1;
                total_cost += M_penalty - u_cost[od2];
                --total_served;

                x[u] = best_12_j;
                add_cap1(best_12_j);
                add_gt1(best_12_j);
                total_cost += u_cost[best_12_j] - M_penalty;
                ++total_served;

                unserved_f[uidx] = v1;
                unserved_f.push_back(v2);
                ins_tabu[u] = step + 8 + rng.next_int(10);
                drop_deadline_step = step + 64;
                chain_u = v1;
                if (fill_zero_conflict()) {
                    last_improve_step = step;
                    chain_u = -1;
                }
            } else {
                chain_u = -1;
            }
        }
        sync_to_best();
    };

    if (best_served < n_cov_f) {
        augment_service(std::min(2.5, 0.25 * budget_s), 300000);
    }

    for (int32_t batch = 0; ; ++batch) {
        if (Clock::now() >= deadline) {
            *out_stop_reason = 0;
            break;
        }
        if (std::isfinite(lp_cost) && best_served == n_flights && best_cost <= lp_cost + 1e-6) {
            *out_stop_reason = 2;
            break;
        }

        double batch_start_best = best_cost;
        std::fill(tabu.begin(), tabu.end(), 0);
        global_iter = 0;
        double temp = 0.8 + rng.next_f64() * 4.0;

        for (int32_t i = 0; i < batch_trials; ++i) {
            if ((i & 4095) == 0 && i > 0 && Clock::now() >= deadline) break;
            if (i % 3200 == 0 || overload_streak > 400) {
                sync_to_best();
                temp = 0.8 + rng.next_f64() * 4.0;
            }
            ++global_iter;
            ++(*out_trials_run);

            int64_t total_overload = pair_conflicts1 + total_overload_gt1;
            int32_t f = -1;
            int32_t start = rng.next_int(n_multi);
            if (total_overload > 0) {
                ++overload_streak;
                int32_t fallback_f = -1;
                for (int32_t k = 0; k < n_multi; ++k) {
                    int32_t mf = multi_flights[(start + k) % n_multi];
                    int32_t c = x[mf];
                    if (c < 0) continue;
                    bool ov = (n_cap1 > 0 && occ1[c] > 0);
                    if (!ov && n_gt1 > 0) {
                        for (int32_t ri = u_gt1_off[c]; ri < u_gt1_off[c + 1]; ++ri) {
                            int32_t r = u_gt1_rows[ri];
                            if (gt1_load[r] > gt1_caps[r]) {
                                ov = true;
                                break;
                            }
                        }
                    }
                    if (ov) {
                        if (mf != last_f) {
                            f = mf;
                            break;
                        }
                        if (fallback_f < 0) fallback_f = mf;
                    }
                }
                if (f == -1) f = fallback_f;
            } else {
                overload_streak = 0;
            }
            bool clean = (f == -1);
            if (clean) {
                if (total_overload == 0 && (total_cost < best_cost - 1e-7)) {
                    best_cost = total_cost;
                    best_served = total_served;
                    best = x;
                }
                if (total_served < n_flights && n_cov_f > 0 && (i & 3) == 0) {
                    int32_t u_start = rng.next_int(n_cov_f);
                    for (int32_t k = 0; k < n_cov_f; ++k) {
                        int32_t uf = coverable_flights[(u_start + k) % n_cov_f];
                        if (x[uf] < 0) {
                            f = uf;
                            break;
                        }
                    }
                }
                if (f == -1) f = multi_flights[start];
            }

            int32_t old_d = x[f];
            double old_cost = (old_d >= 0) ? u_cost[old_d] : M_penalty;
            if (n_gt1 > 0 && old_d >= 0) {
                remove_gt1(old_d);
                total_overload = pair_conflicts1 + total_overload_gt1;
            }

            double base_score = std::numeric_limits<double>::max();
            int32_t best_j = -2;
            int32_t best_ov = 0;
            double penalty = 85.0 + rng.next_f64() * 30.0;
            bool asp_possible = (total_overload == 0);
            double asp_margin = best_cost - total_cost - 1e-7;

            for (int32_t j : flight_cols[f]) {
                if (j == old_d) continue;
                int32_t ov_j = (n_cap1 > 0) ? occ1[j] : 0;
                if (n_gt1 > 0) {
                    ov_j += ov_gt1_cand(j);
                }
                bool asp = asp_possible && (ov_j == 0) && ((u_cost[j] - old_cost) < asp_margin);
                if (!asp && tabu[j] > i) continue;

                double s = static_cast<double>(ov_j) * penalty + u_cost[j] -
                           temp * std::log(-std::log(1e-12 + rng.next_f64() * 0.99999999));
                if (clean && ov_j <= 1 && u_cost[j] < old_cost && rng.next_f64() < 0.25) {
                    s -= penalty;
                }
                if (s < base_score) {
                    base_score = s;
                    best_j = j;
                    best_ov = ov_j;
                }
            }

            bool allow_drop = (best_served < n_flights) && (total_served > best_served) &&
                              (old_d >= 0) && (best_j < 0 || (overload_streak > 24 && total_overload + best_ov > 0));
            if (allow_drop) {
                double s_drop = 1.8 * penalty - temp * std::log(-std::log(1e-12 + rng.next_f64() * 0.99999999));
                if (s_drop < base_score) {
                    best_j = -1;
                    best_ov = 0;
                    base_score = s_drop;
                }
            }

            bool reject = (best_j == -2);
            if (!reject && best_j >= 0 && clean) {
                if (best_ov > 0 && u_cost[best_j] >= old_cost && rng.next_f64() < 0.97) {
                    reject = true;
                } else if (best_ov == 0 && u_cost[best_j] > old_cost &&
                           rng.next_f64() > std::exp((old_cost - u_cost[best_j]) / temp)) {
                    reject = true;
                }
            }
            if (!reject && best_j == -1 && old_d >= 0 && total_overload == 0) {
                reject = true;
            }

            int32_t commit_d = reject ? old_d : best_j;
            if (!reject) {
                if (old_d >= 0) {
                    tabu[old_d] = i + 3 + rng.next_int(15);
                    remove_cap1(old_d);
                }
                if (commit_d >= 0) {
                    add_cap1(commit_d);
                }
                double new_c = (commit_d >= 0) ? u_cost[commit_d] : M_penalty;
                total_cost += new_c - old_cost;
                if (old_d < 0 && commit_d >= 0) ++total_served;
                if (old_d >= 0 && commit_d < 0) --total_served;
                x[f] = commit_d;
                last_f = f;
            }
            if (n_gt1 > 0 && commit_d >= 0) {
                add_gt1(commit_d);
            }
            total_overload = pair_conflicts1 + total_overload_gt1;
            if (total_overload == 0 && (total_cost < best_cost - 1e-7)) {
                best_cost = total_cost;
                best_served = total_served;
                best = x;
            }
        }

        int64_t end_overload = pair_conflicts1 + total_overload_gt1;
        if (end_overload == 0 && (total_cost < best_cost - 1e-7)) {
            best_cost = total_cost;
            best_served = total_served;
            best = x;
        }
        if (best_served < n_cov_f && Clock::now() < deadline) {
            augment_service(0.4, 25000);
        }
        *out_batches_run = batch + 1;
        if (*out_traj_len < max_traj_len) {
            int32_t t_idx = (*out_traj_len)++;
            out_traj_elapsed[t_idx] = elapsed_s(t0);
            out_traj_cost[t_idx] = best_cost;
        }
        if (batch_start_best - best_cost > 0.05) {
            stale_batches = 0;
        } else {
            ++stale_batches;
        }
        if (plateau_batches > 0 && batch + 1 >= min_batches && stale_batches >= plateau_batches) {
            *out_stop_reason = 1;
            break;
        }
    }

    for (int32_t f = 0; f < n_flights; ++f) {
        flight_col_io[f] = (best[f] >= 0) ? dense_to_orig[best[f]] : -1;
    }
    *out_best_cost = best_cost;
    *out_best_served = best_served;
    return 0;
}
"""


_LIB_LOCK = threading.Lock()
_LOADED_LIB: ctypes.CDLL | None = None
_TRAJ_CAP = 2048


@dataclass(frozen=True, slots=True)
class BooleanLocalResult:
    """Outcome of cardinality-CDCL Boolean feasibility and tabu local search.

    Attributes
    ------------
    - selection (dict[int, Column]): claim-feasible selection keyed by ``flight_id``.
    - objective_cost (float): objective cost ``n * M - sum(M - delay_s)``.
    - served (int): number of flights served in ``selection``.
    - setup_s (float): CSR row materialization / setup wall seconds.
    - boolean_wall_s (float): Boolean CDCL solve wall seconds.
    - boolean_search_s (float): Phase-1 strict feasibility search wall seconds.
    - boolean_status (str): Boolean solver status string.
    - boolean_served (int): flights served directly after the Boolean stage.
    - boolean_cost (float): schedule objective cost after the Boolean stage.
    - boolean_conflicts (int): CDCL conflict count across Phase 1/Phase 2.
    - local_search_wall_s (float): Tabu local search wall seconds.
    - local_search_batches (int): completed tabu search batches.
    - local_search_trials (int): evaluated flight swap/insertion trials.
    - local_search_stop_reason (str): ``"time_limit"``, ``"plateau"``, ``"lp_optimal"``, or ``"skipped"``.
    - trajectory (tuple[tuple[float, float], ...]): ``(elapsed_s, best_cost)`` checkpoints.
    """

    selection: dict[int, Column]
    objective_cost: float
    served: int
    setup_s: float
    boolean_wall_s: float
    boolean_search_s: float
    boolean_status: str
    boolean_served: int
    boolean_cost: float
    boolean_conflicts: int
    local_search_wall_s: float
    local_search_batches: int
    local_search_trials: int
    local_search_stop_reason: str
    trajectory: tuple[tuple[float, float], ...]


def _remaining(deadline: float | None) -> float:
    """Bound compiler/lock waits against the shared solve deadline."""
    remaining = 120.0 if deadline is None else min(120.0, deadline - time.perf_counter())
    if remaining <= 0.0:
        raise TimeoutError("Boolean/local-search native preparation deadline expired")
    return remaining


def _find_cxx(deadline: float | None) -> list[str]:
    """Locate a working C++17 compiler without relying on external SAT packages."""
    candidates = []
    if env_cxx := os.environ.get("CXX"):
        candidates.append(shlex.split(env_cxx))
    candidates.extend([["clang++"], ["g++"], ["c++"]])
    for cmd in candidates:
        try:
            proc = subprocess.run(
                [*cmd, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=_remaining(deadline),
                check=True,
            )
            _ = proc.stdout
            return cmd
        except (OSError, subprocess.SubprocessError):
            continue
    raise RuntimeError("Boolean local search requires a C++17 compiler (clang++ or g++)")


def _open_cache_lock(path: Path, deadline: float | None) -> TextIO:
    """Acquire an exclusive lock before building the shared cached native binary."""
    lock = path.open("a")
    try:
        lock_deadline = time.perf_counter() + _remaining(deadline)
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return lock
            except BlockingIOError:
                time.sleep(min(0.01, _remaining(lock_deadline)))
    except BaseException:
        lock.close()
        raise


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind strict C argument and return types on the loaded shared library."""
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.cdcl_solve_csr.argtypes = [
        ctypes.c_int32,  # n_flights
        ctypes.c_int32,  # n_cols
        ctypes.c_int32,  # n_rows
        c_i32_p,         # csr_offsets
        c_i32_p,         # csr_indices
        c_i32_p,         # col_flight
        c_i32_p,         # rem_cap
        c_f64_p,         # col_delay
        c_u8_p,          # col_usable
        c_u8_p,          # col_warm
        c_f64_p,         # col_lp_x
        ctypes.c_double, # total_budget_s
        ctypes.c_double, # M_penalty
        c_i32_p,         # out_flight_col
        c_i32_p,         # out_served
        c_f64_p,         # out_cost
        c_f64_p,         # out_phase1_s
        c_i64_p,         # out_conflicts
    ]
    lib.cdcl_solve_csr.restype = ctypes.c_int32

    lib.tabu_local_search_csr.argtypes = [
        ctypes.c_int32,   # n_flights
        ctypes.c_int32,   # n_cols
        ctypes.c_int32,   # n_rows
        c_i32_p,          # csr_offsets
        c_i32_p,          # csr_indices
        c_i32_p,          # col_flight
        c_i32_p,          # rem_cap
        c_f64_p,          # col_delay
        c_u8_p,           # col_usable
        c_i32_p,          # flight_col_io
        ctypes.c_double,  # M_penalty
        ctypes.c_double,  # lp_cost
        ctypes.c_double,  # budget_s
        ctypes.c_int32,   # batch_trials
        ctypes.c_int32,   # plateau_batches
        ctypes.c_int32,   # min_batches
        ctypes.c_uint64,  # seed
        c_f64_p,          # out_best_cost
        c_i32_p,          # out_best_served
        c_i32_p,          # out_batches_run
        c_i64_p,          # out_trials_run
        c_i32_p,          # out_stop_reason
        c_f64_p,          # out_traj_elapsed
        c_f64_p,          # out_traj_cost
        ctypes.c_int32,   # max_traj_len
        c_i32_p,          # out_traj_len
    ]
    lib.tabu_local_search_csr.restype = ctypes.c_int32
    return lib


def load_boolean_local_lib(deadline: float | None = None) -> ctypes.CDLL:
    """Compile (once per source/compiler fingerprint) and load the native C++17 solver library.

    Parameters
    ------------
    - deadline (float | None): optional ``time.perf_counter()`` cutoff for compilation/locking.

    Return
    --------
    - output (ctypes.CDLL): loaded library exposing ``cdcl_solve_csr`` and ``tabu_local_search_csr``.
    """
    global _LOADED_LIB
    with _LIB_LOCK:
        if _LOADED_LIB is not None:
            return _LOADED_LIB
        if sys.platform not in ("darwin", "linux"):
            raise RuntimeError("boolean_local native extension supports macOS and Linux")
        cxx = _find_cxx(deadline)
        ver = subprocess.check_output([*cxx, "--version"], text=True, timeout=_remaining(deadline))
        flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
        meta = {
            "source_sha256": hashlib.sha256(_CPP_SOURCE.encode("utf-8")).hexdigest(),
            "platform": sys.platform,
            "machine": platform.machine(),
            "cxx": cxx,
            "cxx_version": ver.splitlines()[0] if ver else "",
            "flags": flags,
            "abi": 1,
        }
        tag = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:24]
        base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        cache = Path(
            os.environ.get("ZETA_BOOLEAN_LOCAL_CACHE_DIR", str(base / "freespace-sim" / "boolean-local"))
        )
        cache.mkdir(parents=True, exist_ok=True)
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        binary = cache / f"_bool_local_{tag}{suffix}"
        with _open_cache_lock(cache / f"_bool_local_{tag}.lock", deadline):
            if not binary.exists():
                with tempfile.TemporaryDirectory(prefix=f"bool-{tag}-", dir=cache) as tmp:
                    tmpdir = Path(tmp)
                    src = tmpdir / "boolean_local.cpp"
                    src.write_text(_CPP_SOURCE, encoding="utf-8")
                    built = tmpdir / binary.name
                    proc = subprocess.run(
                        [*cxx, *flags, str(src), "-o", str(built)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=_remaining(deadline),
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(f"C++ compile failed for boolean_local: {proc.stderr}")
                    (cache / f"_bool_local_{tag}.json").write_text(json.dumps(meta, indent=2) + "\n")
                    built.replace(binary)
        _LOADED_LIB = _configure_library(ctypes.CDLL(str(binary)))
        return _LOADED_LIB


def solve_csr_arrays(
    *,
    n_flights: int,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    col_flight: np.ndarray,
    rem_cap: np.ndarray,
    col_delay: np.ndarray,
    col_usable: np.ndarray,
    col_warm: np.ndarray,
    col_lp_x: np.ndarray,
    M_penalty: float,
    lp_cost: float = math.nan,
    boolean_budget_s: float = 30.0,
    ls_budget_s: float = 60.0,
    run_local_search: bool = True,
    seed: int = 0,
    batch_trials: int = 300_000,
    plateau_batches: int = 16,
    min_batches: int = 10,
    lib: ctypes.CDLL | None = None,
) -> dict[str, Any]:
    """Run Boolean CDCL followed by optional CSR tabu local search over raw CSR arrays.

    Parameters
    ------------
    - n_flights (int): total flight count ``0..n_flights-1``.
    - csr_offsets (np.ndarray): int32 CSR column offsets of length ``n_cols + 1``.
    - csr_indices (np.ndarray): int32 CSR dense row indices.
    - col_flight (np.ndarray): int32 dense flight index per column.
    - rem_cap (np.ndarray): int32 remaining capacity per CSR row after ``fixed_loads``.
    - col_delay (np.ndarray): float64 weighted delay ``M - col_obj`` per column.
    - col_usable (np.ndarray): uint8 usability indicator per column.
    - col_warm (np.ndarray): uint8 warm-hint mask (e.g. BC rounding selection) for CDCL phases.
    - col_lp_x (np.ndarray): float64 LP weights per column for CDCL VSIDS ordering.
    - M_penalty (float): denial penalty per unserved flight.
    - lp_cost (float): LP delay cost lower bound on this pool (``nan`` when unavailable).
    - boolean_budget_s (float): time budget (s) allocated to the Boolean solver.
    - ls_budget_s (float): time budget (s) allocated to tabu local search.
    - run_local_search (bool): whether to execute tabu local search after CDCL.
    - seed (int): RNG seed for tabu local search.
    - batch_trials (int): number of local-search moves per batch.
    - plateau_batches (int): consecutive non-improving batches triggering early plateau stop.
    - min_batches (int): minimum batches before checking plateau stop.
    - lib (ctypes.CDLL | None): preloaded library handle.

    Return
    --------
    - output (dict[str, Any]): chosen column indices, objectives, counts, timings, and trajectory.
    """
    lib_handle = load_boolean_local_lib() if lib is None else lib
    n_cols = int(col_flight.shape[0])
    n_rows = int(rem_cap.shape[0])
    if n_flights == 0 or n_cols == 0 or not np.any(col_usable):
        return {
            "flight_col": np.full(n_flights, -1, dtype=np.int32),
            "boolean_wall_s": 0.0,
            "boolean_search_s": 0.0,
            "boolean_status": "empty",
            "boolean_served": 0,
            "boolean_cost": float(n_flights) * float(M_penalty),
            "boolean_conflicts": 0,
            "local_search_wall_s": 0.0,
            "local_search_batches": 0,
            "local_search_trials": 0,
            "local_search_stop_reason": "skipped",
            "served": 0,
            "cost": float(n_flights) * float(M_penalty),
            "trajectory": (),
        }

    csr_off_arr = np.ascontiguousarray(csr_offsets, dtype=np.int32)
    csr_idx_arr = np.ascontiguousarray(csr_indices, dtype=np.int32)
    col_flt_arr = np.ascontiguousarray(col_flight, dtype=np.int32)
    rem_cap_arr = np.ascontiguousarray(rem_cap, dtype=np.int32)
    delay_arr = np.ascontiguousarray(col_delay, dtype=np.float64)
    usable_arr = np.ascontiguousarray(col_usable, dtype=np.uint8)
    warm_arr = np.ascontiguousarray(col_warm, dtype=np.uint8)
    lp_arr = np.ascontiguousarray(col_lp_x, dtype=np.float64)
    out_flt_col = np.full(n_flights, -1, dtype=np.int32)

    out_served = ctypes.c_int32(0)
    out_cost = ctypes.c_double(0.0)
    out_p1_s = ctypes.c_double(0.0)
    out_confl = ctypes.c_int64(0)

    b_started = time.monotonic()
    rc = int(
        lib_handle.cdcl_solve_csr(
            ctypes.c_int32(n_flights),
            ctypes.c_int32(n_cols),
            ctypes.c_int32(n_rows),
            csr_off_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            csr_idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            col_flt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rem_cap_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            delay_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            usable_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            warm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            lp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(max(0.05, float(boolean_budget_s))),
            ctypes.c_double(float(M_penalty)),
            out_flt_col.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(out_served),
            ctypes.byref(out_cost),
            ctypes.byref(out_p1_s),
            ctypes.byref(out_confl),
        )
    )
    boolean_wall_s = time.monotonic() - b_started
    status_map = {
        1: "full_sat",
        2: "max_coverage_unsat_p1",
        3: "max_coverage_timeout_p1",
        4: "greedy_fallback",
    }
    bool_status = status_map.get(rc, f"code_{rc}")
    bool_served = int(out_served.value)
    bool_cost = float(out_cost.value)

    base_res: dict[str, Any] = {
        "flight_col": out_flt_col,
        "boolean_wall_s": boolean_wall_s,
        "boolean_search_s": float(out_p1_s.value),
        "boolean_status": bool_status,
        "boolean_served": bool_served,
        "boolean_cost": bool_cost,
        "boolean_conflicts": int(out_confl.value),
        "local_search_wall_s": 0.0,
        "local_search_batches": 0,
        "local_search_trials": 0,
        "local_search_stop_reason": "skipped",
        "served": bool_served,
        "cost": bool_cost,
        "trajectory": (),
    }
    if not run_local_search or ls_budget_s <= 0.0:
        return base_res

    return _run_tabu_stage(
        res=base_res,
        n_flights=n_flights,
        csr_offsets=csr_off_arr,
        csr_indices=csr_idx_arr,
        col_flight=col_flt_arr,
        rem_cap=rem_cap_arr,
        col_delay=delay_arr,
        col_usable=usable_arr,
        col_warm=warm_arr,
        M_penalty=float(M_penalty),
        lp_cost=float(lp_cost) if lp_cost is not None else math.nan,
        ls_budget_s=float(ls_budget_s),
        seed=int(seed),
        plateau_batches=int(plateau_batches),
        min_batches=int(min_batches),
        lib=lib_handle,
        batch_trials=int(batch_trials),
    )


def solve_boolean_local(
    master: RestrictedMaster,
    incumbent: Mapping[int, Column],
    x_lp: np.ndarray | None,
    *,
    lp_cost: float | None = None,
    budget_s: float = 60.0,
    run_local_search: bool = True,
    seed: int = 0,
    plateau_batches: int = 16,
    min_batches: int = 10,
) -> BooleanLocalResult:
    """Solve integer column selection using cardinality-CDCL Boolean search and tabu LS.

    Parameters
    ------------
    - master (RestrictedMaster): restricted master holding the column pool and capacities.
    - incumbent (Mapping[int, Column]): current feasible incumbent used as a polarity hint.
    - x_lp (np.ndarray | None): final LP primal vector aligned with ``master.columns``.
    - lp_cost (float | None): LP delay cost lower bound on this pool.
    - budget_s (float): total wall budget (s) shared between CDCL setup/solve and tabu LS.
    - run_local_search (bool): whether to run tabu local search after Boolean initialization.
    - seed (int): deterministic RNG seed.
    - plateau_batches (int): consecutive non-improving batches before plateau termination.
    - min_batches (int): minimum batches before plateau termination activates.

    Return
    --------
    - output (BooleanLocalResult): feasible route selection and detailed stage metrics.
    """
    setup_started = time.monotonic()
    # C++ CDCL/Tabu reads only master's append-only integer CSR buffers; deferring Gurobi
    # row materialization keeps empty-model lazy MIP solves free of full row sync overhead.
    lib = load_boolean_local_lib()
    csr_offsets, csr_indices, col_flight, col_obj, _ = master._csr_arrays()
    rem_cap = master._initial_rem_caps()
    n_flights = len(master.flight_ids)
    n_cols = len(master._columns)
    M = float(master.params.M)
    col_delay = M - col_obj
    # Check usability: positive net reward (delay < M) and no row already at/below zero rem_cap.
    usable = (col_obj > 0.0).astype(np.uint8)
    if n_cols > 0 and rem_cap.size > 0 and np.any(rem_cap < 1):
        bad = (rem_cap[csr_indices] < 1).astype(np.int32)
        cs = np.empty(bad.size + 1, dtype=np.int32)
        cs[0] = 0
        np.cumsum(bad, out=cs[1:])
        has_bad = (cs[csr_offsets[1:]] - cs[csr_offsets[:-1]]) > 0
        usable[has_bad] = 0

    col_warm = np.zeros(n_cols, dtype=np.uint8)
    for col in incumbent.values():
        idx = master._column_indices.get(col)
        if idx is not None and usable[idx]:
            col_warm[idx] = 1
    if x_lp is not None and x_lp.shape == (n_cols,):
        lp_vec = np.asarray(x_lp, dtype=np.float64)
    else:
        lp_vec = np.zeros(n_cols, dtype=np.float64)
    setup_s = time.monotonic() - setup_started

    total_budget = max(0.05, float(budget_s))
    bool_budget = min(20.0, 0.4 * total_budget) if run_local_search else total_budget
    res = solve_csr_arrays(
        n_flights=n_flights,
        csr_offsets=csr_offsets,
        csr_indices=csr_indices,
        col_flight=col_flight,
        rem_cap=rem_cap,
        col_delay=col_delay,
        col_usable=usable,
        col_warm=col_warm,
        col_lp_x=lp_vec,
        M_penalty=M,
        lp_cost=math.nan if lp_cost is None else float(lp_cost),
        boolean_budget_s=bool_budget,
        ls_budget_s=0.0,  # set below
        run_local_search=False,
        seed=seed,
        lib=lib,
    )
    if run_local_search:
        rem_ls = max(0.0, total_budget - res["boolean_wall_s"])
        # Re-run full coupled call cleanly or invoke tabu directly on CDCL output:
        # Calling tabu directly keeps exact budget accounting without rebuilding CDCL.
        res = _run_tabu_stage(
            res=res,
            n_flights=n_flights,
            csr_offsets=csr_offsets,
            csr_indices=csr_indices,
            col_flight=col_flight,
            rem_cap=rem_cap,
            col_delay=col_delay,
            col_usable=usable,
            col_warm=col_warm,
            M_penalty=M,
            lp_cost=math.nan if lp_cost is None else float(lp_cost),
            ls_budget_s=rem_ls,
            seed=seed,
            plateau_batches=plateau_batches,
            min_batches=min_batches,
            lib=lib,
        )

    columns = master._columns
    selection: dict[int, Column] = {}
    flight_ids = master.flight_ids
    for f_idx, col_idx in enumerate(res["flight_col"]):
        if col_idx >= 0:
            selection[flight_ids[f_idx]] = columns[int(col_idx)]
    return BooleanLocalResult(
        selection=selection,
        objective_cost=float(n_flights * M - master.objective_of(selection)),
        served=len(selection),
        setup_s=setup_s,
        boolean_wall_s=float(res["boolean_wall_s"]),
        boolean_search_s=float(res["boolean_search_s"]),
        boolean_status=str(res["boolean_status"]),
        boolean_served=int(res["boolean_served"]),
        boolean_cost=float(res["boolean_cost"]),
        boolean_conflicts=int(res["boolean_conflicts"]),
        local_search_wall_s=float(res["local_search_wall_s"]),
        local_search_batches=int(res["local_search_batches"]),
        local_search_trials=int(res["local_search_trials"]),
        local_search_stop_reason=str(res["local_search_stop_reason"]),
        trajectory=tuple(res["trajectory"]),
    )


def _run_tabu_stage(
    *,
    res: dict[str, Any],
    n_flights: int,
    csr_offsets: np.ndarray,
    csr_indices: np.ndarray,
    col_flight: np.ndarray,
    rem_cap: np.ndarray,
    col_delay: np.ndarray,
    col_usable: np.ndarray,
    col_warm: np.ndarray,
    M_penalty: float,
    lp_cost: float,
    ls_budget_s: float,
    seed: int,
    plateau_batches: int,
    min_batches: int,
    lib: ctypes.CDLL,
    batch_trials: int = 300_000,
) -> dict[str, Any]:
    """Run CSR tabu local search initialized from the Boolean result or warmer incumbent.

    Parameters
    ------------
    - res (dict[str, Any]): Stage-1 Boolean CDCL output dictionary.
    - n_flights (int): total flight count ``0..n_flights-1``.
    - csr_offsets (np.ndarray): int32 CSR column offsets of length ``n_cols + 1``.
    - csr_indices (np.ndarray): int32 CSR dense row indices.
    - col_flight (np.ndarray): int32 dense flight index per column.
    - rem_cap (np.ndarray): int32 remaining capacity per CSR row.
    - col_delay (np.ndarray): float64 weighted delay ``M - col_obj`` per column.
    - col_usable (np.ndarray): uint8 usability indicator per column.
    - col_warm (np.ndarray): uint8 warm-hint mask for fallback comparison.
    - M_penalty (float): denial penalty per unserved flight.
    - lp_cost (float): LP delay cost lower bound (``nan`` when unavailable).
    - ls_budget_s (float): remaining wall budget (s) for tabu local search.
    - seed (int): deterministic RNG seed.
    - plateau_batches (int): consecutive non-improving batches triggering early stop.
    - min_batches (int): minimum batches before checking plateau stop.
    - lib (ctypes.CDLL): loaded native C++17 solver library.
    - batch_trials (int): number of local-search moves evaluated per batch.

    Return
    --------
    - output (dict[str, Any]): updated result dictionary including tabu LS metrics and trajectory.
    """
    if ls_budget_s <= 0.0:
        return res
    n_cols = int(col_flight.shape[0])
    n_rows = int(rem_cap.shape[0])
    csr_off_arr = np.ascontiguousarray(csr_offsets, dtype=np.int32)
    csr_idx_arr = np.ascontiguousarray(csr_indices, dtype=np.int32)
    col_flt_arr = np.ascontiguousarray(col_flight, dtype=np.int32)
    rem_cap_arr = np.ascontiguousarray(rem_cap, dtype=np.int32)
    delay_arr = np.ascontiguousarray(col_delay, dtype=np.float64)
    usable_arr = np.ascontiguousarray(col_usable, dtype=np.uint8)
    flt_col = np.array(res["flight_col"], dtype=np.int32, copy=True)

    warm_indices = np.flatnonzero(col_warm)
    if warm_indices.size > 0:
        warm_flts = col_flt_arr[warm_indices]
        if warm_flts.size == np.unique(warm_flts).size:
            warm_cost = float(delay_arr[warm_indices].sum()) + float(n_flights - warm_indices.size) * M_penalty
            if warm_indices.size > res["boolean_served"] or (
                warm_indices.size == res["boolean_served"] and warm_cost < res["boolean_cost"] - 1e-7
            ):
                loads = np.zeros(n_rows, dtype=np.int32)
                ok = True
                for wi in warm_indices:
                    sl = csr_idx_arr[csr_off_arr[wi] : csr_off_arr[wi + 1]]
                    loads[sl] += 1
                    if np.any(loads[sl] > rem_cap_arr[sl]):
                        ok = False
                        break
                if ok:
                    flt_col.fill(-1)
                    flt_col[warm_flts] = warm_indices.astype(np.int32)

    traj_t = np.zeros(_TRAJ_CAP, dtype=np.float64)
    traj_c = np.zeros(_TRAJ_CAP, dtype=np.float64)
    out_best_cost = ctypes.c_double(0.0)
    out_best_served = ctypes.c_int32(0)
    out_batches = ctypes.c_int32(0)
    out_trials = ctypes.c_int64(0)
    out_stop = ctypes.c_int32(0)
    out_tlen = ctypes.c_int32(0)

    ls_started = time.monotonic()
    ls_rc = int(
        lib.tabu_local_search_csr(
            ctypes.c_int32(n_flights),
            ctypes.c_int32(n_cols),
            ctypes.c_int32(n_rows),
            csr_off_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            csr_idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            col_flt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rem_cap_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            delay_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            usable_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            flt_col.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_double(M_penalty),
            ctypes.c_double(lp_cost),
            ctypes.c_double(ls_budget_s),
            ctypes.c_int32(batch_trials),
            ctypes.c_int32(plateau_batches),
            ctypes.c_int32(min_batches),
            ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
            ctypes.byref(out_best_cost),
            ctypes.byref(out_best_served),
            ctypes.byref(out_batches),
            ctypes.byref(out_trials),
            ctypes.byref(out_stop),
            traj_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            traj_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(_TRAJ_CAP),
            ctypes.byref(out_tlen),
        )
    )
    ls_wall_s = time.monotonic() - ls_started
    if ls_rc != 0:
        raise RuntimeError(f"tabu_local_search_csr failed with infeasible start (rc={ls_rc})")
    stop_map = {0: "time_limit", 1: "plateau", 2: "lp_optimal"}
    tlen = int(out_tlen.value)
    return {
        **res,
        "flight_col": flt_col,
        "local_search_wall_s": ls_wall_s,
        "local_search_batches": int(out_batches.value),
        "local_search_trials": int(out_trials.value),
        "local_search_stop_reason": stop_map.get(int(out_stop.value), "unknown"),
        "served": int(out_best_served.value),
        "cost": float(out_best_cost.value),
        "trajectory": tuple((float(traj_t[i]), float(traj_c[i])) for i in range(tlen)),
    }


__all__ = ["BooleanLocalResult", "load_boolean_local_lib", "solve_boolean_local", "solve_csr_arrays"]
