"""The flat-array packing says exactly what the object API says.

``dp_prepare`` is answer-neutral by intent: every array restates something
:class:`FlightGraph` or :mod:`.pricing` already computes. That intent is worth nothing
unless it is checked arc-for-arc, so these tests compare against the oracle rather than
against a recorded snapshot -- a snapshot would keep passing after the oracle moved, which
is the failure mode the whole compiled-pricing effort has to avoid.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from freespace_sim.config import SimConfig
from freespace_sim.planner import hexgrid as hg
from freespace_sim.planner.colgen import dp_prepare, pricing
from freespace_sim.planner.colgen.dp_prepare import (
    ARC_FIRST,
    ARC_FIRST_LAST,
    ARC_INTERNAL,
    ARC_LAST,
    PricingWorkspace,
    endpoint_row_ids,
    prepare_forbidden,
    prepare_rows,
    prepare_topology,
)
from freespace_sim.planner.colgen.network import RowKey, build_flight_graph
from freespace_sim.planner.colgen.gpu_prepare import GPUPreparation
from freespace_sim.planner.colgen.objective import DELAY_MODEL, CostModel
from freespace_sim.planner.colgen.params import ColGenParams
from freespace_sim.types import FlightRequest, Terminal, vec


def _cfg(**overrides) -> SimConfig:
    values = {
        "planner": "colgen",
        "flight_levels_m": (100.0,),
        "airspace_ceiling_m": 125.0,
        "region_size_m": (20_000.0, 20_000.0),
        "terminal_airspace_always_active": True,
        "max_ground_delay_s": 48.0,
        "max_detour_factor": 10.0,
    }
    values.update(overrides)
    return SimConfig(**values)


def _point(cell, cfg):
    x, y = hg.hex_center(*cell, hg.circumradius(cfg))
    return vec(x, y, cfg.ground_level_m)


def _plain_graph(cfg, origin=(0, 0), dest=(4, -1), overrun=4):
    params = ColGenParams(solver="highs", max_air_overrun_hops=overrun)
    request = FlightRequest(1, _point(origin, cfg), _point(dest, cfg), 0.0, 0.0)
    return build_flight_graph(request, cfg, (), params)


def _terminal_graph(cfg, origin=(0, 0), dest=(4, -1), overrun=4):
    o, d = _point(origin, cfg), _point(dest, cfg)
    o_term, d_term = Terminal("prep-A", 1, radius=90.0), Terminal("prep-B", 1, radius=90.0)
    request = FlightRequest(2, o, d, 0.0, 0.0, origin_terminal=o_term, dest_terminal=d_term)
    params = ColGenParams(solver="highs", max_air_overrun_hops=overrun)
    return build_flight_graph(request, cfg, [(o, o_term), (d, d_term)], params)


GRAPHS = {"plain": _plain_graph, "terminal": _terminal_graph}


def _origin_lanes(fg):
    """The lane ids `_origin_options` offers, `None` for a laneless origin."""

    return [lane for lane, _cell, _steps in pricing._origin_options(fg)]


def _duals(fg, cfg, seed):
    import random

    rng = random.Random(seed)
    return {
        RowKey.cell(cell[0], cell[1], 0, step): rng.uniform(-2.0, 40.0)
        for cell in list(fg.corridor_cells)[:40]
        for step in range(fg.min_step, min(fg.min_step + 25, fg.max_step + 1))
        if rng.random() < 0.55
    }


# --------------------------------------------------------------------- topology


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_topology_arcs_and_roles_match_the_graph_oracle(shape):
    """Every CSR arc, in order, is what ``outgoing_neighbors`` returns -- roles included.

    Arc ORDER matters as much as arc membership: the reference iterates neighbours in
    ``AXIAL_NEIGHBORS`` order and its dominance keeps the first label to reach a state, so
    a reordered CSR would break ties the other way while looking equivalent.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    assert topo.ok, topo.unsupported_reason

    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    assert cells == sorted(cells), "interning must be a function of the cell set alone"

    for i, cell in enumerate(cells):
        expected = [t for t in fg.outgoing_neighbors(cell) if t in set(cells)]
        lo, hi = int(topo.arc_start[i]), int(topo.arc_start[i + 1])
        got = [cells[int(topo.arc_target[a])] for a in range(lo, hi)]
        assert got == expected, f"arc order/membership diverged at {cell}"
        for a, target in zip(range(lo, hi), expected):
            mask = int(topo.arc_roles[a])
            assert bool(mask & ARC_INTERNAL) == fg.hop_allowed_for_role(
                cell, target, first=False, last=False
            )
            assert bool(mask & ARC_FIRST) == fg.hop_allowed_for_role(
                cell, target, first=True, last=False
            )
            assert bool(mask & ARC_LAST) == fg.hop_allowed_for_role(
                cell, target, first=False, last=True
            )
            assert bool(mask & ARC_FIRST_LAST) == fg.hop_allowed_for_role(
                cell, target, first=True, last=True
            )


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_topology_reads_the_ceiling_rather_than_rebuilding_it(shape):
    """``air_hop_limit`` is ``fg.max_air_hops``, the one bound the search has.

    Pinned because a second copy spelled ``shortest_hops + detour_slack_hops`` would agree at
    the shipped default and diverge everywhere else, so the collapsed knob must not come back.
    """

    cfg = _cfg()
    for overrun in (0, 1, 3, 9):
        fg = GRAPHS[shape](cfg, overrun=overrun)
        topo = prepare_topology(fg, cfg)
        if not topo.ok:
            continue
        assert topo.air_hop_limit == fg.max_air_hops
        assert topo.shortest_hops == fg.shortest_hops
        assert not hasattr(fg, "detour_slack_hops"), "the collapsed knob came back"


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_reverse_remaining_is_admissible_and_no_looser_than_hex_distance(shape):
    """The reverse BFS never over-estimates, and is a real distance where reachable.

    The reference bounds completions with plain hex distance
    (``pricing._distance_lower_bound``). A reverse BFS over real arcs is >= that -- it
    cannot cut corners the corridor does not contain -- and must still be reachable-exact,
    which is what makes it a valid substitute rather than merely a different number.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    assert topo.ok, topo.unsupported_reason
    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    destinations = frozenset(pricing._destination_options(fg))

    for i, cell in enumerate(cells):
        remaining = int(topo.rev_remaining[i])
        hex_lb = min(hg.hex_distance(cell, d) for d in destinations)
        if remaining >= dp_prepare.UNREACHABLE:
            continue
        assert remaining >= hex_lb, (
            f"{cell}: reverse BFS {remaining} below the hex bound {hex_lb}, so it would "
            "prune a completion the reference keeps"
        )
        assert (remaining == 0) == (cell in destinations)


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_hex_remaining_is_the_references_own_distance_bound(shape):
    """``hex_remaining`` IS ``pricing._distance_lower_bound``, cell for cell.

    The priced search must read this and not ``rev_remaining``. Both are admissible, but
    the reverse BFS is *tighter*, and substituting it would prune labels the reference
    explores -- optimality survives, the explored set does not, and the search can then
    certify a different equally optimal column. The reference says as much in
    ``_arc_delay_lower_bound_s``: hex distance is chosen deliberately because it ignores
    walls and corridor shape.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    assert topo.ok
    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    destinations = frozenset(pricing._destination_options(fg))

    for i, cell in enumerate(cells):
        assert int(topo.hex_remaining[i]) == pricing._distance_lower_bound(cell, destinations)
    # Looser everywhere, by construction: hex distance ignores the arcs the BFS follows.
    reachable = topo.rev_remaining < dp_prepare.UNREACHABLE
    assert np.all(topo.hex_remaining[reachable] <= topo.rev_remaining[reachable])

    # Recorded because it bounds what this file can prove: on these small corridors the two
    # arrays are IDENTICAL -- convex enough that following arcs costs nothing over straight
    # hex distance -- so no unit fixture here can detect the kernel reading the wrong one.
    # The guard against that is `analysis/ab_colgen_parity.py`'s density arms, where the
    # corridors are ~105 hops long and bend around real walls.
    assert np.array_equal(topo.hex_remaining, topo.rev_remaining), (
        "a fixture corridor became non-convex; that is fine, but the note above is now stale"
    )


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_claim_only_cells_are_interned_but_unenterable(shape):
    """Endpoint-disc cells outside the reachable set get row ids and nothing else.

    An endpoint's hover cylinder claims a disc around the point, and its rim regularly
    falls outside the forward-reachable set. Those cells must be numbered or the endpoint
    dwell goes partly unpriced, which is a *cheaper wrong answer*. They must equally stay
    out of the search, which is what the two assertions below pin.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    assert topo.ok and rows.ok

    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    reachable = set(dp_prepare._reachable_cells(
        fg, [c for _l, c, _s in pricing._origin_options(fg)]
    ))
    for i, cell in enumerate(cells):
        if cell in reachable:
            continue
        assert int(topo.arc_start[i]) == int(topo.arc_start[i + 1]), (
            f"claim-only cell {cell} has arcs, so the search could enter it"
        )
        assert int(topo.rev_remaining[i]) >= dp_prepare.UNREACHABLE
        assert not topo.dest_mask[i]

    # And every disc cell really did get an id, which is the point of interning them.
    for index in list(rows.origin_disc) + list(rows.dest_disc):
        assert 0 <= int(index) < rows.n_cells


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_topology_arrays_are_read_only(shape):
    """Shared across threads without a lock, so nothing may write to them."""

    cfg = _cfg()
    topo = prepare_topology(GRAPHS[shape](cfg), cfg)
    assert topo.ok
    for name in ("cell_q", "arc_start", "arc_target", "arc_roles", "rev_remaining"):
        with pytest.raises(ValueError):
            getattr(topo, name)[0] = 0


def test_multi_level_dp_prepare_separates_cruise_levels_and_keeps_hover_claims():
    """Per-level DP preparation tags cruise rows by level while keeping full hover cylinders."""
    from freespace_sim.planner.colgen.dp_prepare import CompletionEnvelopes
    from freespace_sim.planner.colgen.objective import level_altitude_s

    cfg = _cfg(
        flight_levels_m=(30.0, 70.0, 110.0),
        airspace_ceiling_m=125.0,
        cost_altitude_change_per_s=0.25,
    )
    request = FlightRequest(1, _point((0, 0), cfg), _point((4, -1), cfg), 0.0, 0.0)
    fg = build_flight_graph(request, cfg, (), ColGenParams(solver="highs", max_air_overrun_hops=4))
    assert fg.levels == (30.0, 70.0, 110.0)

    bounds = []
    for lv in range(cfg.n_levels):
        topo = prepare_topology(fg, cfg, level=lv)
        assert topo.ok and topo.level == lv
        rows = prepare_rows(fg, cfg, topo, level=lv)
        assert rows.level == lv
        # Customer hover endpoints cover every configured cruise level.
        orig_claims = pricing._endpoint_claims(
            fg, cfg, origin=True, step=fg.base_step, timing_steps=0, level=lv,
        )
        assert {r.level for r in orig_claims if r.kind == "cell" and r.level >= 0} == {0, 1, 2}
        # prepare_duals maps cruise cell rows strictly for ``rows.level == lv``.
        topo_cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
        interior = next(c for c in topo_cells if c not in (fg.origin_cell, fg.dest_cell))
        cell_idx = topo_cells.index(interior)
        probe_duals = pricing.DualView(
            {RowKey.cell(*interior, lv_k, fg.base_step + 4): 10.0 * (lv_k + 1) for lv_k in range(cfg.n_levels)},
            cfg,
        )
        prepared_duals = dp_prepare.prepare_duals(probe_duals, fg, topo, rows)
        row_id = rows.row_of_cell(cell_idx, fg.base_step + 4)
        assert prepared_duals.row_id.tolist() == [row_id]
        assert prepared_duals.row_value.tolist() == [pytest.approx(10.0 * (lv + 1))]
        env = CompletionEnvelopes(
            fg, cfg, probe_duals, benefit=1000.0, pi_f=0.0, model=DELAY_MODEL, level=lv,
        )
        bounds.append(env.delay_lower_bound(fg.base_step, None, 1, 0))
        assert level_altitude_s(cfg, lv) >= 0.0
    assert bounds[0] < bounds[1] < bounds[2]


# ------------------------------------------------------------------------- rows


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_endpoint_row_ids_decode_to_the_reference_claim_set(shape):
    """The arithmetic numbering reproduces ``_endpoint_claims`` exactly, key for key.

    Swept over both endpoints and a range of ``timing_steps`` because the two endpoint
    shapes do NOT share a step rule -- a terminal ignores ``timing_steps`` and pads
    nothing, a bare point rounds outward by a drift that scales with it. A single span
    formula passes on one shape and silently mis-claims on the other.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    assert rows.ok, rows.unsupported_reason
    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))

    def decode(row_id: int) -> RowKey:
        assert row_id >= 0, "endpoint row fell outside the numbered clock"
        resource, offset = divmod(row_id, rows.n_steps)
        step = offset + rows.step0
        if resource < rows.n_cells:
            q, r = cells[resource]
            return RowKey.cell(q, r, 0, step)
        slot = resource - rows.n_cells
        terminal = fg.origin_terminal if slot == rows.origin_term_slot else fg.dest_terminal
        return RowKey.term(terminal.id, step)

    checked = 0
    for origin in (True, False):
        for step in range(topo.min_step, min(topo.min_step + 25, topo.max_step + 1)):
            for timing_steps in (0, 1, 3, 11, 40):
                expected = pricing._endpoint_claims_uncached(
                    fg, cfg, origin=origin, step=step, timing_steps=timing_steps
                )
                got = {decode(r) for r in endpoint_row_ids(
                    rows, cfg, origin=origin, step=step, timing_steps=timing_steps
                )}
                assert got == expected, (shape, origin, step, timing_steps)
                checked += 1
    assert checked > 0


def test_row_numbering_is_injective_and_bounded():
    """Two resources never collide, and an out-of-clock step reports -1 rather than wrap."""

    cfg = _cfg()
    fg = _terminal_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    assert rows.ok

    seen = set()
    for cell_index in range(min(rows.n_cells, 40)):
        for step in range(rows.step0, rows.step0 + min(rows.n_steps, 40)):
            row_id = rows.row_of_cell(cell_index, step)
            assert 0 <= row_id < rows.n_rows
            assert row_id not in seen
            seen.add(row_id)
    for slot in range(rows.n_terminals):
        for step in range(rows.step0, rows.step0 + min(rows.n_steps, 40)):
            row_id = rows.row_of_term(slot, step)
            assert 0 <= row_id < rows.n_rows
            assert row_id not in seen
            seen.add(row_id)

    assert rows.row_of_cell(0, rows.step0 - 1) == -1
    assert rows.row_of_cell(0, rows.step0 + rows.n_steps) == -1
    assert rows.row_of_cell(rows.n_cells, rows.step0) == -1


def test_rows_hold_no_table_so_memory_stays_off_the_graph():
    """Nothing per-graph may be O(cells x steps).

    A dense table over that product would not scale across a full scenario, so rows must be
    numbered arithmetically rather than tabulated.
    """

    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    assert rows.ok

    product = rows.n_cells * rows.n_steps
    assert product > 0
    stored = sum(
        int(getattr(rows, name).nbytes) for name in ("origin_disc", "dest_disc")
    )
    assert stored < product, (
        f"PreparedRows stores {stored} bytes against a cell-step product of {product}; "
        "it must number rows arithmetically, not tabulate them"
    )


# -------------------------------------------------------------------- forbidden


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_forbidden_bitset_answers_exactly_the_python_membership_test(shape):
    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    assert rows.ok
    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))

    rng = np.random.default_rng(7)
    chosen = []
    for _ in range(60):
        cell = cells[int(rng.integers(0, len(cells)))]
        step = int(rng.integers(topo.min_step, topo.max_step + 1))
        chosen.append(RowKey.cell(cell, 0, step))
    if rows.n_terminals:
        term = fg.origin_terminal
        chosen += [RowKey.term(term.id, int(rng.integers(topo.min_step, topo.max_step)))
                   for _ in range(10)]
    forbidden = frozenset(chosen)

    packed = prepare_forbidden(forbidden, fg, rows, topo)
    assert packed.n_unmapped == 0, "an in-universe row failed to map, so a claim goes unchecked"

    def bit(row_id: int) -> bool:
        return bool(int(packed.bits[row_id >> 6]) >> (row_id & 63) & 1)

    for index, cell in enumerate(cells):
        for step in range(topo.min_step, min(topo.min_step + 30, topo.max_step + 1)):
            key = RowKey.cell(cell, 0, step)
            assert bit(rows.row_of_cell(index, step)) == (key in forbidden), (cell, step)


def test_forbidden_ignores_rows_this_flight_can_never_claim():
    """Foreign cells and other levels are out of universe, not unmapped."""

    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    far = RowKey.cell((999, -999), 0, topo.min_step)
    other_level = RowKey.cell(
        (int(topo.cell_q[0]), int(topo.cell_r[0])), 1, topo.min_step
    )
    packed = prepare_forbidden(frozenset({far, other_level}), fg, rows, topo)
    assert packed.n_set == 0 and packed.n_unmapped == 0 and not packed.any


def test_forbidden_counts_an_in_universe_row_it_cannot_number():
    """A claimable resource at an un-numbered step must be reported, never dropped.

    Dropping it would let the compiled search return a column touching a saturated row --
    the one failure mode of this structure that produces a wrong answer rather than a slow
    one, so the caller is told and refuses the compiled path.
    """

    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    cell = (int(topo.cell_q[0]), int(topo.cell_r[0]))
    outside = RowKey.cell(cell, 0, rows.step0 + rows.n_steps + 5)
    packed = prepare_forbidden(frozenset({outside}), fg, rows, topo)
    assert packed.n_unmapped == 1 and packed.n_set == 0


def test_forbidden_bits_are_read_only_on_every_path_including_the_empty_one():
    """Mutability is part of the numba TYPE, so an inconsistent flag costs a compile.

    `array(uint64, 1d, C)` and `readonly array(uint64, 1d, C)` are two different signatures
    of `_price_dag`. A solve sees both shapes -- the sweep passes an empty exclusion set and
    repair passes a populated one -- so if the empty fast path returned a writable array the
    kernel would compile a SECOND specialization, against the solve's own deadline.

    The flag, not the contents, is the contract here: an empty bitset forbids nothing on
    either path, so this can never be caught by asserting on behaviour.
    """

    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)

    empty = prepare_forbidden(frozenset(), fg, rows, topo)
    cell = (int(topo.cell_q[0]), int(topo.cell_r[0]))
    populated = prepare_forbidden(frozenset({RowKey.cell(cell, 0, topo.min_step)}), fg, rows, topo)

    assert empty.n_set == 0 and populated.n_set == 1, "the fixture stopped covering both paths"
    assert not empty.bits.flags.writeable, "empty path returns a writable bitset"
    assert not populated.bits.flags.writeable


# ------------------------------------------------------------------------ duals


def _duals_for(fg, topo, rng, count=120):
    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    duals = {}
    for _ in range(count):
        cell = cells[int(rng.integers(0, len(cells)))]
        step = int(rng.integers(topo.min_step - 2, topo.max_step + 2))
        key = RowKey.cell(cell, 0, step)
        duals[key] = duals.get(key, 0.0) + float(rng.gamma(2.0, 3.0))
    for terminal in (fg.origin_terminal, fg.dest_terminal):
        if terminal is None:
            continue
        for _ in range(20):
            step = int(rng.integers(topo.min_step, topo.max_step))
            key = RowKey.term(terminal.id, step)
            duals[key] = duals.get(key, 0.0) + float(rng.gamma(2.0, 3.0))
    return duals


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_prepared_visit_cost_is_bit_identical_to_dualview(shape):
    """Not approximately equal -- the same float.

    ``visit_cost`` sits in the innermost arc loop and its value flows straight into a
    label score, which dominance then compares for equality. An ulp of drift would let the
    compiled search break a tie the reference breaks the other way and return a different
    (equally optimal) column, which is exactly the divergence a parity test exists to
    catch.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    rng = np.random.default_rng(23)
    view = pricing.DualView(_duals_for(fg, topo, rng), cfg)
    prepared = dp_prepare.prepare_duals(view, fg, topo, rows)

    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    checked = 0
    for index, cell in enumerate(cells):
        for step in range(topo.min_step, min(topo.min_step + 40, topo.max_step + 1)):
            assert prepared.visit_cost(index, step) == view.visit_cost(cell, 0, step), (
                cell, step
            )
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_prepared_row_cost_is_bit_identical_to_dualview(shape):
    """Per-row prices must be the stored values, not prefix-sum differences.

    ``claim_cost`` sums exactly these numbers with ``math.fsum``. Recovering a row's price
    as ``prefix[k+1] - prefix[k]`` looks equivalent and is not: ``(a + v) - a != v`` in
    floating point once ``a`` is large relative to ``v``, which is the normal case partway
    along a busy cell's series.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    rng = np.random.default_rng(29)
    view = pricing.DualView(_duals_for(fg, topo, rng), cfg)
    prepared = dp_prepare.prepare_duals(view, fg, topo, rows)
    assert prepared.n_out_of_range == 0

    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    for index, cell in enumerate(cells):
        for step in range(topo.min_step, min(topo.min_step + 30, topo.max_step + 1)):
            row_id = rows.row_of_cell(index, step)
            assert prepared.row_cost(row_id) == view.row_cost(RowKey.cell(cell, 0, step))
    for slot, terminal in enumerate(
        [t for t in (fg.origin_terminal, fg.dest_terminal) if t is not None][: rows.n_terminals]
    ):
        for step in range(topo.min_step, min(topo.min_step + 30, topo.max_step + 1)):
            row_id = rows.row_of_term(slot, step)
            assert prepared.row_cost(row_id) == view.row_cost(RowKey.term(terminal.id, step))


def test_prepared_duals_carry_the_negative_credit_shortcut():
    """``max_negative_credit`` gates a whole-search shortcut, so it must come across."""

    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    cell = (int(topo.cell_q[0]), int(topo.cell_r[0]))
    view = pricing.DualView({RowKey.cell(cell, 0, topo.min_step): -1e-9}, cfg)
    prepared = dp_prepare.prepare_duals(view, fg, topo, rows)
    assert prepared.max_negative_credit == view.max_negative_credit != 0.0


def test_unpriced_resources_report_zero_not_a_missing_series():
    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    prepared = dp_prepare.prepare_duals(pricing.DualView({}, cfg), fg, topo, rows)
    assert prepared.visit_cost(0, topo.min_step) == 0.0
    assert prepared.row_cost(rows.row_of_cell(0, topo.min_step)) == 0.0
    assert prepared.row_cost(-1) == 0.0


# --------------------------------------------------------------------- variants


def _reference_roots(fg, cfg, view, model, air_hop_limit):
    """Re-derive ``_best_column``'s root labels through pricing's own helpers.

    Built from the reference's components rather than from ``prepare_variants``' logic, so
    a packing bug shows up as a disagreement. It cannot catch a shared misunderstanding of
    those helpers -- that is what end-to-end column parity is for -- but it does catch the
    failures this structure can introduce on its own: a dropped guard, a mis-ordered union,
    a lane skipped, an unweighted score.
    """

    offsets = view.offsets
    destinations = frozenset(pricing._destination_options(fg))
    roots = {}
    for departure_step in range(fg.base_step, fg.latest_departure_step + 1):
        ground_delay_s = (departure_step - fg.base_step) * cfg.dt_s
        ground_score = -model.ground_weight * ground_delay_s
        origin_claims = pricing._endpoint_claims(
            fg, cfg, origin=True, step=departure_step, timing_steps=0
        )
        for lane_idx, cell, lane_steps in pricing._origin_options(fg):
            distance_to_go = min(hg.hex_distance(cell, d) for d in destinations)
            start_step = departure_step + fg.takeoff_steps[0] + lane_steps
            if start_step >= fg.max_step:
                continue
            if start_step + distance_to_go > fg.max_step:
                continue
            if distance_to_go > air_hop_limit:
                continue
            start_claims = origin_claims | pricing._visit_claims(cell, 0, start_step, offsets)
            lane_dist = None if lane_idx is None else fg.origin_lanes[lane_idx].dist
            leg = pricing._fold_leg_s(fg.request.origin, fg.origin_terminal, lane_dist, cfg)
            roots[(departure_step, -1 if lane_idx is None else lane_idx)] = (
                cell,
                start_step,
                ground_score - model.air_weight * leg - view.claim_cost(start_claims),
                view.active_claims(start_claims),
            )
    return roots


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_variants_are_the_reference_root_labels(shape):
    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    rng = np.random.default_rng(41)
    view = pricing.DualView(_duals_for(fg, topo, rng), cfg)
    variants = dp_prepare.prepare_variants(fg, cfg, view, topo, rows)
    assert variants.ok

    expected = _reference_roots(fg, cfg, view, DELAY_MODEL, topo.air_hop_limit)
    cells = list(zip(topo.cell_q.tolist(), topo.cell_r.tolist()))
    got = {}
    for i in range(variants.n_variants):
        got[(int(variants.departure_step[i]), int(variants.lane_idx[i]))] = (
            cells[int(variants.cell[i])],
            int(variants.start_step[i]),
            float(variants.score[i]),
        )
    assert set(got) == set(expected), "variant set differs from the reference roots"
    for key, (cell, start_step, score) in got.items():
        want_cell, want_start, want_score, _paid = expected[key]
        assert (cell, start_step) == (want_cell, want_start), key
        assert score == want_score, key   # bit-identical: this IS the label score


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_paid_class_merges_exactly_the_roots_the_reference_merges(shape):
    """Equal paid-row sets share a class; unequal ones never do.

    The reference's dominance key holds the paid-row SET, so two roots at different
    departures that paid the same rows may merge downstream. Interning on variant id
    instead stays optimal but explores more and can break a tie the other way -- a
    divergence that shows up as a different (equally good) column, not as a failure.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    rng = np.random.default_rng(43)
    view = pricing.DualView(_duals_for(fg, topo, rng), cfg)
    variants = dp_prepare.prepare_variants(fg, cfg, view, topo, rows)
    expected = _reference_roots(fg, cfg, view, DELAY_MODEL, topo.air_hop_limit)

    by_class: dict[int, set] = {}
    for i in range(variants.n_variants):
        key = (int(variants.departure_step[i]), int(variants.lane_idx[i]))
        by_class.setdefault(int(variants.paid_class[i]), set()).add(expected[key][3])
    for paid_class, sets in by_class.items():
        assert len(sets) == 1, f"class {paid_class} merged distinct paid-row sets"
    assert len({next(iter(s)) for s in by_class.values()}) == len(by_class), (
        "two classes hold the same paid-row set, so roots the reference merges stay apart"
    )


def test_variant_scores_are_denominated_in_the_objective():
    """A ground-heavy model must move the score, or the kernel prices the wrong thing.

    The label score is the search's ranking currency and dominance prunes on it, so an
    unweighted score calls two labels tied where the objective strictly prefers one. Silent
    -- the search still returns *a* column.
    """

    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    view = pricing.DualView({}, cfg)

    plain = dp_prepare.prepare_variants(fg, cfg, view, topo, rows, model=DELAY_MODEL)
    heavy = dp_prepare.prepare_variants(
        fg, cfg, view, topo, rows, model=CostModel(ground_weight=7.0, air_weight=1.0)
    )
    assert plain.n_variants == heavy.n_variants

    moved = 0
    for i in range(plain.n_variants):
        ground = (int(plain.departure_step[i]) - fg.base_step) * cfg.dt_s
        if ground == 0.0:
            continue
        # Ground is the only term the weighting changed, and it enters the score negated.
        assert float(heavy.score[i]) == pytest.approx(
            float(plain.score[i]) - 6.0 * ground, abs=1e-9
        )
        assert float(heavy.ground_delay_s[i]) == pytest.approx(7.0 * ground)
        moved += 1
    assert moved > 0, "fixture has no ground delay, so it cannot see the weighting"


def test_cutoff_prefilters_departures_without_dropping_a_winner():
    """The ground prefilter may only drop departures that provably cannot beat the cutoff."""

    cfg = _cfg()
    fg = _plain_graph(cfg)
    topo = prepare_topology(fg, cfg)
    rows = prepare_rows(fg, cfg, topo)
    view = pricing.DualView({}, cfg)

    unfiltered = dp_prepare.prepare_variants(fg, cfg, view, topo, rows, benefit=1000.0)
    assert unfiltered.n_departures_prefiltered == 0

    # A cutoff just under the best possible root score keeps only the earliest departures.
    best = float(max(unfiltered.score))
    filtered = dp_prepare.prepare_variants(
        fg, cfg, view, topo, rows, benefit=1000.0, cost_cutoff=1000.0 + best - 1e-9
    )
    assert filtered.n_departures_prefiltered > 0
    assert filtered.n_variants < unfiltered.n_variants
    kept = {int(filtered.departure_step[i]) for i in range(filtered.n_variants)}
    # Every surviving variant must be one the unfiltered pass also produced, unchanged.
    lookup = {
        (int(unfiltered.departure_step[i]), int(unfiltered.lane_idx[i])): float(unfiltered.score[i])
        for i in range(unfiltered.n_variants)
    }
    for i in range(filtered.n_variants):
        key = (int(filtered.departure_step[i]), int(filtered.lane_idx[i]))
        assert float(filtered.score[i]) == lookup[key]
    # And the best root survived -- a prefilter that drops the winner is the failure mode.
    assert max(kept) >= 0 and float(max(filtered.score)) == best


# -------------------------------------------------------------------- workspace


def test_workspace_grows_geometrically_and_reuses_its_arena():
    """Growth is a power-of-two ladder, and a big-enough buffer is never reallocated."""

    ws = PricingWorkspace()
    ws.ensure(1000, 10)
    first = ws.stamp
    assert ws.n_rows_capacity >= 1000
    ws.ensure(900, 5)
    assert ws.stamp is first, "a sufficient buffer must be kept, not re-allocated"

    ws.ensure(ws.n_rows_capacity + 1, 10)
    assert ws.stamp is not first
    assert ws.n_rows_capacity & (ws.n_rows_capacity - 1) == 0, "ladder must stay a power of two"


def test_workspace_generation_stamp_never_reads_stale():
    """A regrown buffer restarts stamping, or fresh zeros would read as 'already seen'."""

    ws = PricingWorkspace()
    ws.ensure(2048, 16)
    for _ in range(5):
        ws.next_generation()
    generation = ws.stamp_gen
    ws.stamp[3] = generation                      # pretend row 3 was visited
    ws.ensure(ws.n_rows_capacity + 1, 16)         # regrow
    assert ws.stamp_gen == 0
    assert ws.next_generation() == 1
    assert int(ws.stamp[3]) == 0, "regrown arena must not carry a live stamp"


# ------------------------------------------------------- the completion gate, split lazily


def _eager_envelope(envelopes, departure_step, lane_idx):
    """Rebuild `completion_envelope` the way it was before the lazy split.

    Deliberately NOT a call to `envelope()`: this is the independent re-derivation the split
    has to agree with, so it recomputes both halves in one pass exactly as the reference's
    closure does.
    """

    import math

    fg = envelopes._fg
    lane_steps = 0 if lane_idx is None else fg.origin_lanes[lane_idx].steps
    corridor_start = departure_step + fg.takeoff_steps[0] + lane_steps
    max_total_hops = min(fg.max_step - corridor_start, fg.max_air_hops)
    delay_lbs = [math.inf]
    dest_costs = [math.inf]
    incumbent = envelopes.incumbent
    for total_hops in range(1, max_total_hops + 1):
        delay_lb = envelopes.delay_lower_bound(departure_step, lane_idx, total_hops, 0)
        if incumbent is not None and (
            envelopes.benefit - envelopes._pi_f - delay_lb
            + envelopes._view.max_negative_credit
            < incumbent[0] - pricing._RECOMPUTE_EPS
        ):
            break
        cost = envelopes._destination_cost(corridor_start + total_hops, total_hops)
        if not math.isfinite(cost):
            delay_lbs.append(math.inf)
            dest_costs.append(math.inf)
            continue
        delay_lbs.append(delay_lb)
        dest_costs.append(cost)
    return tuple(delay_lbs), tuple(dest_costs)


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_completion_envelope_split_reproduces_the_eager_form(shape):
    """Deferring the destination half must not move the envelope, in value or in LENGTH.

    The length is the part that would fail silently. It is decided by a `break` that reads
    `delay_lb` alone -- which is why the halves can be split at all -- and it is itself a
    prune, since `can_compete` returns False outright on `first_hops >= len(delay_lbs)`.
    An envelope that came back one entry shorter would prune labels the reference keeps and
    return a different, equally optimal column.
    """

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    view = pricing.DualView(_duals(fg, cfg, 606), cfg)
    seed = pricing.seed_column(fg, cfg)
    incumbent = (
        100.0 - seed.delay_s - view.claim_cost(seed.claims),
        seed,
    )
    envelopes = dp_prepare.CompletionEnvelopes(
        fg, cfg, view, benefit=100.0, pi_f=0.0, incumbent=incumbent
    )

    checked = 0
    for departure_step in range(fg.base_step, min(fg.base_step + 6, fg.latest_departure_step + 1)):
        for lane_idx in _origin_lanes(fg):
            expected = _eager_envelope(envelopes, departure_step, lane_idx)
            assert envelopes.envelope(departure_step, lane_idx) == expected
            checked += 1
    assert checked >= 3, "the fixture swept too few keys to be a real check"


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_can_compete_agrees_with_the_eager_envelope_everywhere(shape):
    """The gate's verdict, swept over the arguments the search actually supplies.

    `minimum_total_hops` is swept across the envelope's length because most real calls are
    answered by `first_hops >= len(delay_lbs)` and never touch the destination half at all --
    so a split that got the length right and the values wrong would pass on the common case
    and fail only where it decides the answer.
    """

    import math

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    view = pricing.DualView(_duals(fg, cfg, 606), cfg)
    seed = pricing.seed_column(fg, cfg)
    incumbent = (100.0 - seed.delay_s - view.claim_cost(seed.claims), seed)

    def expected(envelopes, departure_step, lane_idx, minimum_total_hops, paid, exact):
        delay_lbs, dest_costs = _eager_envelope(envelopes, departure_step, lane_idx)
        first_hops = max(1, minimum_total_hops)
        if first_hops >= len(delay_lbs):
            return False
        prefix = envelopes.incumbent_prefix
        origin_lane_tie = -1 if lane_idx is None else lane_idx
        paid_lb = max(0.0, paid - (0.0 if exact else pricing._RECOMPUTE_EPS))
        for total_hops in range(first_hops, len(delay_lbs)):
            union = max(paid_lb, dest_costs[total_hops])
            bound = (
                envelopes.benefit - envelopes._pi_f - delay_lbs[total_hops] - union
                + envelopes._view.max_negative_credit
            )
            if bound > incumbent[0] + pricing._SCORE_EPS:
                return True
            if not exact and bound >= incumbent[0] - pricing._RECOMPUTE_EPS:
                return True
            if abs(bound - incumbent[0]) <= pricing._SCORE_EPS:
                if (total_hops, departure_step, origin_lane_tie,
                        envelopes.destination_lane_tie) <= prefix:
                    return True
        return False

    checked = agreed_true = 0
    for departure_step in range(fg.base_step, min(fg.base_step + 4, fg.latest_departure_step + 1)):
        for lane_idx in _origin_lanes(fg):
            fresh = dp_prepare.CompletionEnvelopes(
                fg, cfg, view, benefit=100.0, pi_f=0.0, incumbent=incumbent
            )
            length = len(_eager_envelope(fresh, departure_step, lane_idx)[0])
            for hops in (0, 1, max(1, length // 2), length - 1, length, length + 5):
                for paid, exact in ((0.0, True), (5.0, False), (math.inf, False)):
                    lazy = dp_prepare.CompletionEnvelopes(
                        fg, cfg, view, benefit=100.0, pi_f=0.0, incumbent=incumbent
                    )
                    got = lazy.can_compete(
                        departure_step, lane_idx, hops, paid, paid_duals_exact=exact
                    )
                    want = expected(fresh, departure_step, lane_idx, hops, paid, exact)
                    assert got is want, (departure_step, lane_idx, hops, paid, exact)
                    checked += 1
                    agreed_true += int(got)
    assert checked >= 50, f"only {checked} verdicts compared"
    assert 0 < agreed_true < checked, "the sweep never exercised both verdicts"


# ------------------------------------------------------ invocation-local preparation reuse


def _assert_prepared_exact(actual, expected):
    """Compare packed records byte-for-byte, including float order and CSR class IDs."""
    from dataclasses import fields

    for field in fields(expected):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(right, np.ndarray):
            assert left.dtype == right.dtype, field.name
            assert left.shape == right.shape, field.name
            assert left.tobytes() == right.tobytes(), field.name
        else:
            assert left == right, field.name


@pytest.mark.parametrize("shape", sorted(GRAPHS))
@pytest.mark.parametrize("preparer", [dp_prepare.PricingPreparation, GPUPreparation])
@pytest.mark.parametrize("fresh_call", [False, True])
@pytest.mark.parametrize("pi_f", [0.0, 0.137])
def test_pricing_preparation_stages_match_fresh_bounds_and_variants(shape, preparer, fresh_call, pi_f):
    """Changing cutoffs, root restrictions and rewind must not share search-state pruning."""
    from dataclasses import replace

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    view = pricing.DualView(_duals(fg, cfg, 903), cfg)
    seed = pricing.seed_column(fg, cfg)
    benefit = 1000.0
    strong = (benefit - seed.delay_s - view.claim_cost(seed.claims) - pi_f, seed)
    weak = (-1000.0, seed)
    tied = (strong[0], replace(seed, departure_step=seed.departure_step + 1))
    context = preparer(
        fg, cfg, view, benefit=benefit, pi_f=pi_f, model=DELAY_MODEL, forbidden_rows=frozenset())
    topology, rows = context.topology_rows
    _assert_prepared_exact(context.duals, dp_prepare.prepare_duals(view, fg, topology, rows))
    _assert_prepared_exact(context.forbidden, prepare_forbidden(frozenset(), fg, rows, topology))
    unrestricted = dp_prepare.prepare_variants(fg, cfg, view, topology, rows, benefit=benefit)
    roots = [(int(dep), int(lane)) for dep, lane in
             zip(unrestricted.departure_step, unrestricted.lane_idx, strict=True)]
    assert len(roots) > 2
    keep = frozenset(roots[:2])
    stages = [(None, None), (weak, keep), (strong, keep), (strong, None),
              (tied, None), (weak, None), (None, None)]
    for incumbent, restriction in stages:
        if fresh_call:
            context = preparer(
                fg, cfg, view, benefit=benefit, pi_f=pi_f, model=DELAY_MODEL,
                forbidden_rows=frozenset())
        shared = context.envelopes(incumbent, None)
        fresh = dp_prepare.CompletionEnvelopes(
            fg, cfg, view, benefit=benefit, pi_f=pi_f, model=DELAY_MODEL,
            forbidden_rows=frozenset(), incumbent=incumbent)
        kwargs = dict(benefit=benefit, pi_f=pi_f, model=DELAY_MODEL,
                      cost_cutoff=None if incumbent is None else incumbent[0],
                      keep_roots=restriction)
        actual = dp_prepare.prepare_variants(
            fg, cfg, view, topology, rows, envelopes=shared, preparation=context, **kwargs)
        expected = dp_prepare.prepare_variants(
            fg, cfg, view, topology, rows, envelopes=fresh, **kwargs)
        _assert_prepared_exact(actual, expected)
        if restriction is not None:
            assert set(zip(actual.departure_step, actual.lane_idx)) <= restriction
        if incumbent is None and restriction is None:
            assert actual.n_variants == unrestricted.n_variants
        # Explicitly materialize keys as the native envelope arena does. Updating its
        # incumbent and rewinding must restore THIS stage's initial cutoff, not ranking's.
        for departure, lane in roots[:3]:
            lane = None if lane < 0 else lane
            assert shared.envelope(departure, lane) == fresh.envelope(departure, lane)
        keys = shared.built_keys()
        assert keys == fresh.built_keys()
        shared.set_incumbent((strong[0] + 100.0, seed))
        fresh.set_incumbent((strong[0] + 100.0, seed))
        shared.rewind(keys)
        fresh.rewind(keys)
        assert shared.incumbent == fresh.incumbent == incumbent
        for departure, lane in keys:
            assert shared.envelope(departure, lane) == fresh.envelope(departure, lane)
    # A warm destination memo must not suppress the new stage's deadline check.
    departure, lane = roots[0]
    with pytest.raises(pricing.PricingTimeout):
        expired = context.envelopes(None, 0.0)
        expired.envelope(departure, None if lane < 0 else lane)


@dataclass(frozen=True, slots=True)
class _ExplicitAirModel(CostModel):
    """An objective whose ``evaluate`` tells an omitted air term from an explicit zero.

    The cached completion bound must make the same ``evaluate`` calls as the oracle
    ``pricing._arc_delay_lower_bound_s``; with this model any deviation moves the value.
    """

    def evaluate(self, *, ground_s, air_hold_s=0.0, air_detour_s=None):
        """Charge an extra 0.5 only when the caller passes ``air_detour_s`` explicitly."""
        if air_detour_s is None:
            return CostModel.evaluate(self, ground_s=ground_s, air_hold_s=air_hold_s)
        return 0.5 + CostModel.evaluate(
            self, ground_s=ground_s, air_hold_s=air_hold_s, air_detour_s=air_detour_s)


@pytest.mark.parametrize("shape", sorted(GRAPHS))
@pytest.mark.parametrize("preparer", [dp_prepare.PricingPreparation, GPUPreparation])
@pytest.mark.parametrize("force_fold_fallback", [False, True])
def test_pricing_preparation_current_subproblem_scope_and_prices(
    shape, preparer, force_fold_fallback, monkeypatch,
):
    """A new invocation must price current duals, forbidden rows and objective weights."""
    if force_fold_fallback:
        original_fold = pricing._terminal_fold_leg_s

        def unretained_fold(*args, **kwargs):
            """Exercise the ground-only bound when a terminal lane corner is dropped."""
            leg, _retained = original_fold(*args, **kwargs)
            return leg, False

        monkeypatch.setattr(pricing, "_terminal_fold_leg_s", unretained_fold)
    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    seed = pricing.seed_column(fg, cfg)
    forbidden = set()
    views = [pricing.DualView({}, cfg), pricing.DualView(_duals(fg, cfg, 904), cfg)]
    model = DELAY_MODEL
    context = preparer(
        fg, cfg, views[0], benefit=1000.0, pi_f=0.0, model=model, forbidden_rows=forbidden)
    topology, rows = context.topology_rows
    # Warm the cached empty mask, then mutate the caller's set. It must not silently
    # turn the cached data into an answer to a different repair problem.
    context.forbidden
    forbidden.add(next(iter(seed.claims)))
    with pytest.raises(ValueError, match="another subproblem"):
        context.check(fg, cfg, views[0], 1000.0, 0.0, model, forbidden)
    for change in (dict(view=views[1]), dict(pi_f=1.0), dict(benefit=999.0),
                   dict(model=CostModel(ground_weight=7.0, air_weight=1.0))):
        scope = dict(fg=fg, cfg=cfg, view=views[0], benefit=1000.0, pi_f=0.0,
                     model=model, forbidden_rows=frozenset())
        scope.update(change)
        with pytest.raises(ValueError, match="another subproblem"):
            context.check(**scope)
    with pytest.raises(ValueError, match="another subproblem"):
        dp_prepare.prepare_variants(fg, cfg, views[1], topology, rows,
                                    benefit=1000.0, preparation=context)
    for view, exclusions, objective in (
        (views[0], frozenset(), model),
        (views[0], frozenset(), model),
        (views[1], frozenset(forbidden), model),
        (views[0], frozenset(), model),
        (views[1], frozenset(forbidden), CostModel(ground_weight=7.3, air_weight=1.7)),
        (views[1], frozenset(forbidden), CostModel(ground_weight=7.3, air_weight=1.7)),
        (pricing.DualView({next(iter(seed.claims)): -1e-12}, cfg), frozenset(), model),
        (views[0], frozenset(), _ExplicitAirModel(ground_weight=7.3, air_weight=1.7)),
        (views[0], frozenset(), _ExplicitAirModel(ground_weight=7.3, air_weight=1.7)),
        (views[0], frozenset(), model),
    ):
        current = preparer(
            fg, cfg, view, benefit=1000.0, pi_f=0.0, model=objective, forbidden_rows=exclusions)
        _assert_prepared_exact(current.duals, dp_prepare.prepare_duals(view, fg, topology, rows))
        _assert_prepared_exact(current.forbidden, prepare_forbidden(exclusions, fg, rows, topology))
        for _ in range(2):
            kwargs = dict(benefit=1000.0, pi_f=0.0, model=objective, forbidden_rows=exclusions)
            actual = dp_prepare.prepare_variants(
                fg, cfg, view, topology, rows, preparation=current,
                envelopes=current.envelopes(None, None), **kwargs)
            expected = dp_prepare.prepare_variants(
                fg, cfg, view, topology, rows,
                envelopes=dp_prepare.CompletionEnvelopes(fg, cfg, view, **kwargs), **kwargs)
            _assert_prepared_exact(actual, expected)
            for departure, lane in zip(actual.departure_step[:3], actual.lane_idx[:3], strict=True):
                departure, lane = int(departure), None if lane < 0 else int(lane)
                shared = current.envelopes(None, None)
                fresh = dp_prepare.CompletionEnvelopes(fg, cfg, view, **kwargs)
                assert shared.envelope(departure, lane) == _eager_envelope(fresh, departure, lane)

    # Configuration changes and rebuilt domains must not inherit the old scalar ruler.
    from dataclasses import replace

    for current_cfg, current_fg in (
        (replace(cfg, nominal_speed_mps=cfg.nominal_speed_mps * 1.25), fg),
        (cfg, replace(fg, base_step=fg.base_step - 1, max_air_hops=fg.max_air_hops + 2)),
        (cfg, fg),
    ):
        view = pricing.DualView({}, current_cfg)
        current = preparer(
            current_fg, current_cfg, view, benefit=1000.0, pi_f=0.0,
            model=model, forbidden_rows=frozenset())
        shared = current.envelopes(None, None)
        fresh = dp_prepare.CompletionEnvelopes(
            current_fg, current_cfg, view, benefit=1000.0, pi_f=0.0, model=model)
        for lane in _origin_lanes(current_fg):
            for departure in range(current_fg.base_step, current_fg.base_step + 3):
                assert shared._delay_envelope(departure, lane) == fresh._delay_envelope(
                    departure, lane)


@pytest.mark.parametrize("shape", sorted(GRAPHS))
def test_gpu_unpriced_memberships_are_complete_bounded_and_reusable(shape, monkeypatch):
    """Warm roots retain zero-priced/terminal rows and rebuild exactly after cache eviction."""
    from freespace_sim.planner.colgen import gpu_prepare

    cfg = _cfg()
    fg = GRAPHS[shape](cfg)
    topo, rows = dp_prepare.prepared_for(fg, cfg)
    view = pricing.DualView({}, cfg)
    context = GPUPreparation(fg, cfg, view, benefit=0.0, pi_f=0.0,
                             model=DELAY_MODEL, forbidden_rows=frozenset())
    packing = context.packing
    expected = _reference_roots(fg, cfg, view, DELAY_MODEL, topo.air_hop_limit)
    first = dp_prepare.prepare_variants(fg, cfg, view, topo, rows, preparation=context)
    builds = packing.claim_builds
    assert builds > 0
    for _ in range(2):
        current = GPUPreparation(fg, cfg, view, benefit=0.0, pi_f=0.0,
                                 model=DELAY_MODEL, forbidden_rows=frozenset())
        actual = dp_prepare.prepare_variants(fg, cfg, view, topo, rows, preparation=current)
        _assert_prepared_exact(actual, first)
    assert packing.claim_builds == builds
    for (departure, lane), (cell, step, _, _) in expected.items():
        origin = pricing._endpoint_claims_uncached(
            fg, cfg, origin=True, step=departure, timing_steps=0)
        claims = origin | pricing._visit_claims(cell, 0, step, view.offsets)
        assert context.root_claims(departure, None if lane < 0 else lane,
                                   origin, cell, step) == claims
    all_rows = set().union(*packing.claims.values())
    assert all_rows and all(view.row_cost(row) == 0.0 for row in all_rows)
    if shape == "terminal":
        assert any(row.kind == "term" for row in all_rows)
    # Clear before lowering the budget; eviction must affect reuse, never domain coverage.
    packing.claims.clear()
    packing.claim_rows = 0
    monkeypatch.setattr(gpu_prepare, "_MAX_CLAIM_ROWS", 8)
    changed = pricing.DualView({row: (-1.0 if i % 2 else 3.0)
                               for i, row in enumerate(sorted(all_rows))}, cfg)
    current = GPUPreparation(fg, cfg, changed, benefit=0.0, pi_f=0.0,
                             model=DELAY_MODEL, forbidden_rows=frozenset(), retain_root_claims=True)
    actual = dp_prepare.prepare_variants(fg, cfg, changed, topo, rows, preparation=current)
    reference = dp_prepare.prepare_variants(fg, cfg, changed, topo, rows)
    _assert_prepared_exact(actual, reference)
    assert packing.claim_rows <= 8
    builds = packing.claim_builds
    for variant in range(actual.n_variants):
        departure, lane, cell, step = map(int, (actual.departure_step[variant],
            actual.lane_idx[variant], actual.cell[variant], actual.start_step[variant]))
        current.root_claims(departure, None if lane < 0 else lane,
                            current.origin_claims(departure), packing.cells[cell], step)
    # A bounded persistent cache must not force this call's verifier to rebuild its own roots.
    assert packing.claim_builds == builds
    old = dict(packing.claims)

    def interrupted():
        """A failed exact-membership build must leave the preceding cache intact."""
        raise pricing.PricingTimeout()

    with pytest.raises(pricing.PricingTimeout):
        packing.membership(("interrupted",), interrupted)
    assert dict(packing.claims) == old
