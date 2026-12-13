# Compile storage and its accessors directly; exact retired charges remain Python objects.
cdef class _Labels:
    cdef public object ints, floats
    cdef public long long[:, ::1] int_view
    cdef public double[:, ::1] float_view
    cdef public list retired, floors
    cdef public Py_ssize_t size
    cdef public bint compiled, native
    cpdef Py_ssize_t add(
        self, Py_ssize_t node, Py_ssize_t parent, Py_ssize_t context,
        Py_ssize_t paid, Py_ssize_t sequence, bint terminal, bint first,
        double stamp, double length, double positive, double canonical_length,
        object retired, double floor=*,
    )
    cpdef tuple path(self, Py_ssize_t label, tuple cells)


cdef class _RowTable:
    cdef public tuple rows
    cdef public dict ids, spaces
    cdef public object blocked, positive, offsets, steps, row_ids, marks, generation


cdef extern from *:
    """
    #include <math.h>
    #include <stdint.h>
    #include <string.h>
    static uint64_t _zeta_state_bits(double value) {
        uint64_t bits;
        if (value == 0.0) return 0;
        memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
    static uint64_t _zeta_state_mix(uint64_t first, uint64_t second) {
        second += UINT64_C(0x9e3779b97f4a7c15);
        second = (second ^ (second >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        second = (second ^ (second >> 27)) * UINT64_C(0x94d049bb133111eb);
        return (first ^ second ^ (second >> 31)) * UINT64_C(0x9e3779b97f4a7c15);
    }
    static inline double _zeta_nextafter_down(double x) {
        return nextafter(x, -INFINITY);
    }
    static inline double _zeta_rint(double x) {
        return rint(x);
    }
    static inline double _zeta_ulp_pos(double x) {
        double mag = fabs(x);
        if (mag == 0.0) return 5e-324;
        int exp = 0;
        frexp(mag, &exp);
        int shift = exp - 53;
        return ldexp(1.0, shift > -1074 ? shift : -1074);
    }
    static inline double _zeta_numpy_exact_indexed_leaf_sum(
        const double* prices, const long long* paid, Py_ssize_t start, Py_ssize_t n
    ) {
        if (n == 0) return 0.0;
        if (n < 8) {
            double res = -0.0;
            for (Py_ssize_t i = 0; i < n; ++i) {
                res += prices[paid[start + i]];
            }
            return res;
        }
        double r0 = prices[paid[start + 0]];
        double r1 = prices[paid[start + 1]];
        double r2 = prices[paid[start + 2]];
        double r3 = prices[paid[start + 3]];
        double r4 = prices[paid[start + 4]];
        double r5 = prices[paid[start + 5]];
        double r6 = prices[paid[start + 6]];
        double r7 = prices[paid[start + 7]];
        Py_ssize_t end8 = n - (n % 8);
        for (Py_ssize_t i = 8; i < end8; i += 8) {
            Py_ssize_t idx = start + i;
            r0 += prices[paid[idx + 0]];
            r1 += prices[paid[idx + 1]];
            r2 += prices[paid[idx + 2]];
            r3 += prices[paid[idx + 3]];
            r4 += prices[paid[idx + 4]];
            r5 += prices[paid[idx + 5]];
            r6 += prices[paid[idx + 6]];
            r7 += prices[paid[idx + 7]];
        }
        double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (Py_ssize_t i = end8; i < n; ++i) {
            res += prices[paid[start + i]];
        }
        return res;
    }
    static inline double _zeta_numpy_exact_indexed_sum(
        const double* prices, const long long* paid, Py_ssize_t n
    ) {
        if (n <= 128) {
            return _zeta_numpy_exact_indexed_leaf_sum(prices, paid, 0, n);
        }
        int op_stack[256];
        Py_ssize_t s_stack[256];
        Py_ssize_t n_stack[256];
        double vals[128];
        int wp = 1;
        op_stack[0] = 0;
        s_stack[0] = 0;
        n_stack[0] = n;
        int vp = 0;
        while (wp > 0) {
            wp -= 1;
            if (op_stack[wp] == 1) {
                vp -= 1;
                vals[vp - 1] = vals[vp - 1] + vals[vp];
            } else {
                Py_ssize_t cur_s = s_stack[wp];
                Py_ssize_t cur_n = n_stack[wp];
                if (cur_n <= 128) {
                    vals[vp] = _zeta_numpy_exact_indexed_leaf_sum(prices, paid, cur_s, cur_n);
                    vp += 1;
                } else {
                    Py_ssize_t half = cur_n / 2;
                    half -= half % 8;
                    op_stack[wp] = 1;
                    wp += 1;
                    op_stack[wp] = 0;
                    s_stack[wp] = cur_s + half;
                    n_stack[wp] = cur_n - half;
                    wp += 1;
                    op_stack[wp] = 0;
                    s_stack[wp] = cur_s;
                    n_stack[wp] = half;
                    wp += 1;
                }
            }
        }
        return vals[0];
    }
    static inline double _zeta_price_floor(
        double cost, double positive, double negative, double error, double tolerance
    ) {
        if (!isfinite(cost) || !isfinite(positive) || !isfinite(negative) || !isfinite(error)) {
            return -INFINITY;
        }
        double credit = nextafter(positive + negative, -INFINITY);
        credit = nextafter(credit - error, -INFINITY);
        double value = nextafter(cost + credit, -INFINITY);
        return nextafter(value - tolerance, -INFINITY);
    }
    static inline double _zeta_suffix_combine(
        double ground, double length, double fold_val, double reference,
        double coeff_pos, double coeff_neg, long long eff_units, double quantum,
        double positive_paid, double ov, long long n_paid,
        double negative, double combined_guard
    ) {
        double interior_positive;
        if (n_paid == 0 || ov <= 0.0) {
            interior_positive = positive_paid > 0.0 ? positive_paid : 0.0;
        } else {
            double ov_up = ov + (double)(n_paid + 2) * _zeta_ulp_pos(ov);
            if (positive_paid > ov_up) {
                double diff = nextafter(positive_paid - ov_up, -INFINITY);
                interior_positive = diff > 0.0 ? diff : 0.0;
            } else {
                interior_positive = 0.0;
            }
        }
        double s1 = nextafter(length + fold_val, -INFINITY);
        double delta_m = nextafter(s1 - reference, -INFINITY);
        double coeff = delta_m >= 0.0 ? coeff_pos : coeff_neg;
        double air_offset = nextafter(coeff * delta_m, -INFINITY);
        double rem_value = nextafter((double)eff_units * quantum, -INFINITY);
        double total = nextafter(ground + air_offset, -INFINITY);
        total = nextafter(total + rem_value, -INFINITY);
        total = nextafter(total + interior_positive, -INFINITY);
        total = nextafter(total + negative, -INFINITY);
        total = nextafter(total - combined_guard, -INFINITY);
        return isfinite(total) ? total : -INFINITY;
    }
    """
    unsigned long long _zeta_state_bits(double value) noexcept
    unsigned long long _zeta_state_mix(unsigned long long first, unsigned long long second) noexcept
    double _zeta_nextafter_down(double x) noexcept
    double _zeta_rint(double x) noexcept
    double _zeta_numpy_exact_indexed_sum(
        const double* prices, const long long* paid, Py_ssize_t n,
    ) noexcept
    double _zeta_price_floor(
        double cost, double positive, double negative, double error, double tolerance,
    ) noexcept
    double _zeta_suffix_combine(
        double ground, double length, double fold_val, double reference,
        double coeff_pos, double coeff_neg, long long eff_units, double quantum,
        double positive_paid, double ov, long long n_paid,
        double negative, double combined_guard,
    ) noexcept


cdef class _StateIndex:
    cdef public Py_ssize_t size
    cdef long long[::1] slots
    cdef long long[:, ::1] integers
    cdef double[:, ::1] clocks
    cdef unsigned long long[::1] hashes
    cdef void _grow(self) except *
    cdef Py_ssize_t _intern(
        self, long long kind, long long node, long long context, double stamp,
        double length, double canonical, long long roles, long long sequence,
        unsigned long long hashed,
    ) except -1
    cpdef tuple keys(
        self, long long node, long long context, double stamp, double length,
        double canonical, bint terminal, bint first, long long sequence,
        bint broad, bint shorter,
    )


cdef class _NativeClosestFirstQueue:
    cdef public long long last_kind, last_wlabel, last_index
    cdef long long entry_count, next_serial, raw_size, out_size, elig_size, live_count
    cdef double cutoff
    cdef public double tie_band
    cdef double[::1] e_floor, e_dist
    cdef long long[::1] e_serial, e_label, e_kind, e_wlabel, e_index
    cdef long long[::1] live_serial, raw_heap, out_heap, elig_heap
    cdef void _grow_live(self, Py_ssize_t label) except *
    cdef void _grow_entries(self) except *
    cdef void _grow_heap(self, int which) except *
    cdef bint _less(self, long long a, long long b, bint by_dist) except -1
    cdef void _sift_up(self, long long[::1] heap, Py_ssize_t pos, bint by_dist) except *
    cdef void _sift_down(self, long long[::1] heap, Py_ssize_t size, Py_ssize_t pos, bint by_dist) except *
    cdef void _push_heap(self, int which, long long eid) except *
    cdef long long _pop_heap(self, int which) except -1
    cdef Py_ssize_t _compact_one_heap(
        self, long long[::1] heap, Py_ssize_t size, long long[::1] remap, bint by_dist,
    ) except -1
    cdef void _compact(self) except *
    cpdef void discard(self, Py_ssize_t label) except *
    cpdef void push_work(
        self, double floor, double distance, Py_ssize_t label,
        long long kind, long long wlabel, long long index,
    ) except *
    cpdef void push(self, double floor, double distance, Py_ssize_t label, object work) except *
    cpdef double floor(self) except? -1.0
    cpdef void pop_step(self, double floor, double limit) except *
    cpdef tuple pop(self, double floor, double limit)
    cpdef list live_entries(self)
    cpdef tuple _export_state(self)


cdef class _NativeSuffixBound:
    cdef bint unconstrained_turns
    cdef long long base_tick, ticks, n_headings, inf_units, n_ctx, n_nodes
    cdef long long withheld_suffix, withheld_sink
    cdef double reference, coeff_pos, coeff_neg, quantum, max_length
    cdef double negative, combined_guard
    cdef long long[::1] ctx_has_nonterm, ctx_has_term, ctx_goal_node, node_to_dp
    cdef double[::1] ctx_ground, ctx_fold_nonterm, ctx_fold_term
    cdef long long[:, :, ::1] table
    cdef long long[:, ::1] first_table
    cdef long long[::1] sink_units
    cdef double[::1] suffix_prices, sink_prices
    cpdef double floor_at(
        self, Py_ssize_t node, Py_ssize_t context, double stamp, double length,
        double positive_paid, object paid, bint terminal, bint first, long long heading,
    ) except? -1.0


cpdef tuple _native_successor_scan(
    double[::1] distances, double[::1] remainings, double length, double positive,
    double inherited_floor, double ground, double fold, double reference,
    double air_weight, double nominal_speed, double negative, double tolerance,
    double max_length, double best, double price_error=*,
)
