#!/usr/bin/env python3
"""Near-linear O(|G| log |G|) black-box Stage-2 inversion and motif census.

Given an expanded `mpmct1` circuit with the standard 4*n sandwich port layout
(inputs on [0, n), zero padding on [n, 4n), constrained output on [n, 2n)),
this tool performs a static O(|G| log |G|) structural pass with zero access to
generation metadata or secrets:

  1. Matches opposite-direction CNOT pairs `CNOT(to, from); CNOT(from, to)`
     that have no intervening writes to either wire (persistent carrier
     migration from `preprocessing_shuffling.rs`), reconstructing the
     physical-to-logical role map `p2r` and tracking NOT-push parity shifts
     (including pre-swap interleaved reads between the two CNOTs).
  2. Locates the cross-half copy seam (either v14/v15 V-gadget k=2 gates or
     classic k=1 CNOT copy gates) and extracts an equivalent low-half forward
     circuit `C_rec` covering both `three-mask` and `embedded-masking` modes.
  3. Uses a single black-box forward evaluation at x = 0^n to calibrate the
     constant output offset, inverts `C_rec` directly for a requested target
     (default 0x0) plus random targets, and independently verifies every
     candidate preimage on the untouched input circuit.
  4. Optionally counts interleave-invariant helper-bracket motifs (`k3_bvb`
     and `delta5` from `three_mask/fire.rs`) across the raw gate tape.

Scope note: this tool targets standalone Stage-2 outputs (and Stage-2 plus
`fcompress`). It does NOT invert full 6-stage TDP circuits after Stage 3
database mixing, Stage 5 crossing, or Stage 6 adaptive resynthesis.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import time

Gate = tuple[int, int, tuple[tuple[int, int], ...]]


def load_mpmct1(path: Path) -> tuple[int, list[Gate]]:
    """Parse and strictly validate an expanded `mpmct1` gate tape."""
    gates: list[Gate] = []
    with path.open("r", encoding="utf-8") as source:
        header = source.readline().split()
        if len(header) != 3 or header[0] != "mpmct1":
            raise ValueError(f"invalid mpmct1 header in {path}")
        n_wires = int(header[1])
        expected_gates = int(header[2])
        if n_wires <= 0 or expected_gates < 0:
            raise ValueError(f"invalid mpmct1 dimensions in {path}")
        for line_number, line in enumerate(source, start=2):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 3:
                raise ValueError(f"short gate at line {line_number}")
            target = int(parts[0])
            comp = int(parts[1])
            width = int(parts[2])
            if (
                comp not in (0, 1)
                or width < 0
                or len(parts) != 3 + 2 * width
                or not 0 <= target < n_wires
            ):
                raise ValueError(f"malformed gate at line {line_number}")
            ctrls_list: list[tuple[int, int]] = []
            seen: set[int] = set()
            for offset in range(width):
                wire = int(parts[3 + 2 * offset])
                pol = int(parts[4 + 2 * offset])
                if (
                    not 0 <= wire < n_wires
                    or pol not in (0, 1)
                    or wire == target
                    or wire in seen
                ):
                    raise ValueError(f"invalid control at line {line_number}")
                seen.add(wire)
                ctrls_list.append((wire, pol))
            gates.append((target, comp, tuple(ctrls_list)))
    if len(gates) != expected_gates:
        raise ValueError(
            f"gate count mismatch in {path}: header={expected_gates} parsed={len(gates)}"
        )
    return n_wires, gates


def int_to_bits(value: int, width: int) -> list[int]:
    return [(value >> idx) & 1 for idx in range(width)]


def bits_to_int(bits: list[int]) -> int:
    out = 0
    for idx, bit in enumerate(bits):
        if bit:
            out |= 1 << idx
    return out


def padded_hex(value: int, bits: int) -> str:
    return "0x" + format(value, f"0{(bits + 3) // 4}x")


def eval_circuit_bits(n_wires: int, gates: list[Gate], state_init: list[int]) -> list[int]:
    """Evaluate an mpmct1 gate list on an explicit bit vector of length `n_wires`."""
    if len(state_init) != n_wires:
        raise ValueError(f"expected {n_wires} initial bits, got {len(state_init)}")
    state = list(state_init)
    for target, comp, ctrls in gates:
        fires = 1
        for wire, pol in ctrls:
            bit = state[wire] if pol else (1 - state[wire])
            if not bit:
                fires = 0
                break
        if comp:
            fires ^= 1
        if fires:
            state[target] ^= 1
    return state


def track_migration_swaps(
    n_wires: int,
    gates: list[Gate],
    data_width: int,
    n_logical: int | None = None,
    max_swap_gap: int = 32768,
) -> tuple[list[Gate], list[int], int, int]:
    """Undo persistent carrier-migration 2-CNOT swaps in O(|G| log |G|).

    Matches opposite-direction CNOT pairs `(a, b)` followed by `(b, a)` within
    `max_swap_gap` gates that have no intervening writes to `a` or `b`. Only
    pairs touching at least one data role (`< data_width`) are applied so
    band-only CNOTs in opening guards are left alone.

    When NOT-push has inverted control polarities (`p1 ^ p2 == 1`), emits the
    induced logical `X` flip on either migrated low-half role (`rb < n_logical`
    at `i1` and `ra < n_logical` at `i2`) and adjusts interleaved pre-swap reads
    of physical wire `b` between `i1` and `i2`.
    """
    if n_logical is None:
        n_logical = data_width // 2
    writes_by_wire: list[list[int]] = [[] for _ in range(n_wires)]
    for idx, (target, _, _) in enumerate(gates):
        writes_by_wire[target].append(idx)

    def has_write_between(wire: int, lo: int, hi: int) -> bool:
        positions = writes_by_wire[wire]
        pos = bisect.bisect_right(positions, lo)
        return pos < len(positions) and positions[pos] < hi

    pending: dict[tuple[int, int], list[int]] = defaultdict(list)
    matched: list[tuple[int, int, int, int]] = []
    for idx, (target, comp, ctrls) in enumerate(gates):
        if len(ctrls) != 1 or comp != 0:
            continue
        ctrl_wire = ctrls[0][0]
        did_match = False
        reverse_queue = pending.get((ctrl_wire, target))
        if reverse_queue:
            for q_idx, i1 in enumerate(reverse_queue):
                if (
                    idx - i1 <= max_swap_gap
                    and not has_write_between(target, i1, idx)
                    and not has_write_between(ctrl_wire, i1, idx)
                ):
                    reverse_queue.pop(q_idx)
                    matched.append((i1, idx, ctrl_wire, target))
                    did_match = True
                    break
        if not did_match:
            pending[(target, ctrl_wire)].append(idx)

    swap_first = {i1: (a, b, i2) for i1, i2, a, b in matched}
    swap_second = {i2: (a, b) for i1, i2, a, b in matched}

    p2r = list(range(n_wires))
    saved_role: dict[tuple[int, int], tuple[int, int]] = {}
    mid_b_flip: dict[int, int] = {}
    logical_gates: list[Gate] = []
    swaps_applied = 0

    for idx, (target, comp, ctrls) in enumerate(gates):
        if idx in swap_first:
            a, b, i2 = swap_first[idx]
            ra, rb = p2r[a], p2r[b]
            if ra < data_width or rb < data_width:
                p1 = ctrls[0][1]
                p2 = gates[i2][2][0][1]
                parity_diff = p1 ^ p2
                saved_role[(a, b)] = (ra, parity_diff)
                p2r[a] = rb
                swaps_applied += 1
                if parity_diff:
                    if rb < n_logical:
                        logical_gates.append((rb, 0, ()))
                    mid_b_flip[b] = mid_b_flip.get(b, 0) ^ 1
                continue
        if idx in swap_second:
            a, b = swap_second[idx]
            if (a, b) in saved_role:
                ra, parity_diff = saved_role.pop((a, b))
                p2r[b] = ra
                mid_b_flip.pop(b, None)
                if parity_diff and ra < n_logical:
                    logical_gates.append((ra, 0, ()))
                continue
        lt = p2r[target]
        lc = tuple(sorted((p2r[w], p ^ mid_b_flip.get(w, 0)) for w, p in ctrls))
        logical_gates.append((lt, comp, lc))

    return logical_gates, p2r, len(matched), swaps_applied


def extract_source_circuit(
    logical_gates: list[Gate],
    n: int,
    output_start: int,
    data_width: int,
) -> tuple[list[Gate], str, int]:
    """Locate the cross-half copy seam and extract the low-half forward circuit `C_rec`.

    Handles both v14/v15 V-gadget `k=2` copy seams and classic `k=1` CNOT copy
    seams, as well as both `three-mask` (data-only `k<=2` gates) and
    `embedded-masking` (where `comp=1` band-only `g57` masks flip data-wire
    constant parities up through `max(fc)`).
    """
    out_end = output_start + n
    first_c_gate = next(
        (
            idx
            for idx, (t, _, ctrls) in enumerate(logical_gates)
            if t < n and len(ctrls) == 2 and all(w < n for w, _ in ctrls)
        ),
        0,
    )

    # Prefer v14/v15 V-gadget k=2 cross-half copy seam.
    copy_gates = [
        (idx, t, comp, ctrls)
        for idx, (t, comp, ctrls) in enumerate(logical_gates)
        if idx > first_c_gate
        and len(ctrls) == 2
        and output_start <= t < out_end
        and any(w < n for w, _ in ctrls)
        and all(w < data_width for w, _ in ctrls)
    ]
    seam_kind = "v_gadget_k2"

    # Fall back to classic N-CNOT copy seam if no k=2 cross-half gates exist.
    if not copy_gates:
        copy_gates = [
            (idx, t, comp, ctrls)
            for idx, (t, comp, ctrls) in enumerate(logical_gates)
            if idx > first_c_gate
            and len(ctrls) == 1
            and output_start <= t < out_end
            and ctrls[0][0] < n
        ]
        seam_kind = "classic_k1" if copy_gates else "none"

    n_lg = len(logical_gates)
    first_copy_read = [n_lg] * n
    for idx, _, _, ctrls in copy_gates:
        for w, _ in ctrls:
            if w < n and idx < first_copy_read[w]:
                first_copy_read[w] = idx
    max_fc = max(first_copy_read) if copy_gates else n_lg

    c_rec: list[Gate] = []
    for idx, (t, comp, ctrls) in enumerate(logical_gates):
        if not (t < n and idx < max_fc):
            continue
        if len(ctrls) <= 2 and all(w < n for w, _ in ctrls):
            if idx < first_copy_read[t]:
                c_rec.append((t, comp, ctrls))
        elif comp == 1 and all(w >= data_width for w, _ in ctrls):
            # Constant-1 mask parity flip from embedded-masking g57 band masks.
            c_rec.append((t, 0, ()))

    return c_rec, seam_kind, len(copy_gates)


def count_structural_motifs(n_wires: int, gates: list[Gate]) -> tuple[int, int]:
    """Count interleave-invariant dirty-helper brackets across the raw tape.

    For each `k=2` write `h ^= a & b`, inspects `h`'s immediately preceding and
    following read epochs (all reads of `h` between adjacent writes to `h`):
      - `delta5`: a target `t not in {a, b}` shares >= 2 identical partner
        controls `{h, c1}, {h, c2}` across both epochs (`emit_cubic_delta_readonly`).
      - `k3_bvb`: a target `t not in {a, b}` shares 1 identical partner control
        `{h, c}` across both epochs (`borrowed_mcx_chain` / `B V B`).
    """
    touches: list[list[tuple[int, bool]]] = [[] for _ in range(n_wires)]
    for idx, (target, _, ctrls) in enumerate(gates):
        touches[target].append((idx, True))
        for wire, _ in ctrls:
            touches[wire].append((idx, False))

    k3_bvb = 0
    delta5 = 0
    for h in range(n_wires):
        tl = touches[h]
        length = len(tl)
        writes = [pos for pos, (_, is_write) in enumerate(tl) if is_write]
        for wi, pos in enumerate(writes):
            gate_idx = tl[pos][0]
            _, _, cv = gates[gate_idx]
            if len(cv) != 2:
                continue
            cv_wires = (cv[0][0], cv[1][0])
            lo = writes[wi - 1] + 1 if wi > 0 else 0
            hi = writes[wi + 1] if wi + 1 < len(writes) else length

            left: dict[int, set[int]] = defaultdict(set)
            for q in range(lo, pos):
                t, _, c = gates[tl[q][0]]
                if len(c) == 2 and t != cv_wires[0] and t != cv_wires[1]:
                    other = c[1][0] if c[0][0] == h else c[0][0]
                    left[t].add(other)
            if not left:
                continue

            right: dict[int, set[int]] = defaultdict(set)
            for q in range(pos + 1, hi):
                t, _, c = gates[tl[q][0]]
                if len(c) == 2 and t != cv_wires[0] and t != cv_wires[1]:
                    other = c[1][0] if c[0][0] == h else c[0][0]
                    right[t].add(other)

            for t, left_partners in left.items():
                right_partners = right.get(t)
                if not right_partners:
                    continue
                common = len(left_partners & right_partners)
                if common >= 2:
                    delta5 += 1
                elif common == 1:
                    k3_bvb += 1

    return k3_bvb, delta5


@dataclass
class AuditResult:
    circuit: str
    n: int
    output_start: int
    total_wires: int
    total_gates: int
    swaps_matched: int
    swaps_applied: int
    data_port_identity: int
    copy_seam_kind: str
    copy_seam_gates: int
    extracted_c_gates: int
    extracted_c_k2_gates: int
    attack_seconds: float
    target_hex: str
    candidate_input_hex: str
    verified_output_hex: str
    target_hamming_error: int
    target_verified: bool
    random_targets_tested: int
    random_targets_verified: int
    motif_k3_bvb: int | None = None
    motif_delta5: int | None = None
    motif_seconds: float | None = None
    truth_cd_overlap: int | None = None
    truth_cd_total: int | None = None


def audit_circuit(
    circuit_path: Path,
    *,
    n: int | None = None,
    output_start: int | None = None,
    target_int: int = 0,
    random_targets: int = 10,
    seed: int = 999,
    max_swap_gap: int = 32768,
    compute_motifs: bool = True,
    truth_sandwich_path: Path | None = None,
) -> AuditResult:
    """Run the full black-box structural audit and independent preimage check."""
    n_wires, gates = load_mpmct1(circuit_path)
    if n is None:
        if n_wires % 4 != 0:
            raise ValueError(
                f"total_wires={n_wires} is not divisible by 4; pass --n explicitly"
            )
        n = n_wires // 4
    if output_start is None:
        output_start = n
    data_width = output_start + n
    if n <= 0 or output_start < n or data_width > n_wires:
        raise ValueError(
            f"invalid layout: n={n}, output_start={output_start}, total_wires={n_wires}"
        )
    logical_mask = (1 << n) - 1
    if target_int < 0 or (target_int & ~logical_mask):
        raise ValueError(f"target {hex(target_int)} is wider than n={n} bits")

    t0 = time.perf_counter()
    logical_gates, p2r, swaps_matched, swaps_applied = track_migration_swaps(
        n_wires,
        gates,
        data_width=data_width,
        n_logical=n,
        max_swap_gap=max_swap_gap,
    )
    data_port_identity = sum(1 for w in range(data_width) if p2r[w] == w)

    c_rec, seam_kind, copy_count = extract_source_circuit(
        logical_gates, n=n, output_start=output_start, data_width=data_width
    )
    c_k2 = sum(1 for _, _, ctrls in c_rec if len(ctrls) == 2)

    # Single black-box query at x = 0^n to calibrate constant output mask c_out.
    zero_x = [0] * n
    zero_full_out = eval_circuit_bits(n_wires, gates, [0] * n_wires)
    y_true_0 = zero_full_out[output_start : output_start + n]
    y_rec_0 = eval_circuit_bits(n, c_rec, zero_x)
    c_out = [a ^ b for a, b in zip(y_true_0, y_rec_0)]
    c_inv = list(reversed(c_rec))

    target_bits = int_to_bits(target_int, n)
    cand_bits = eval_circuit_bits(
        n, c_inv, [a ^ b for a, b in zip(target_bits, c_out)]
    )
    attack_seconds = time.perf_counter() - t0

    # Independent verification on the untouched input circuit.
    verified_full = eval_circuit_bits(n_wires, gates, cand_bits + [0] * (n_wires - n))
    verified_out_bits = verified_full[output_start : output_start + n]
    hamming_err = sum(a ^ b for a, b in zip(verified_out_bits, target_bits))

    rng = random.Random(seed)
    rand_hits = 0
    for _ in range(random_targets):
        yt = [rng.randint(0, 1) for _ in range(n)]
        xc = eval_circuit_bits(n, c_inv, [a ^ b for a, b in zip(yt, c_out)])
        fo = eval_circuit_bits(n_wires, gates, xc + [0] * (n_wires - n))
        if fo[output_start : output_start + n] == yt:
            rand_hits += 1

    motif_k3: int | None = None
    motif_d5: int | None = None
    motif_sec: float | None = None
    if compute_motifs:
        tm0 = time.perf_counter()
        motif_k3, motif_d5 = count_structural_motifs(n_wires, gates)
        motif_sec = time.perf_counter() - tm0

    truth_overlap: int | None = None
    truth_total: int | None = None
    if truth_sandwich_path is not None:
        _, ts_gates = load_mpmct1(truth_sandwich_path)
        truth_cd = [
            (t, min(c[0][0], c[1][0]), max(c[0][0], c[1][0]))
            for t, _, c in ts_gates
            if t < n and len(c) == 2 and all(w < n for w, _ in c)
        ]
        rec_cd = [
            (t, c[0][0], c[1][0])
            for t, _, c in logical_gates
            if t < n and len(c) == 2 and all(w < n for w, _ in c)
        ]
        truth_overlap = sum((Counter(rec_cd) & Counter(truth_cd)).values())
        truth_total = len(truth_cd)

    return AuditResult(
        circuit=str(circuit_path),
        n=n,
        output_start=output_start,
        total_wires=n_wires,
        total_gates=len(gates),
        swaps_matched=swaps_matched,
        swaps_applied=swaps_applied,
        data_port_identity=data_port_identity,
        copy_seam_kind=seam_kind,
        copy_seam_gates=copy_count,
        extracted_c_gates=len(c_rec),
        extracted_c_k2_gates=c_k2,
        attack_seconds=round(attack_seconds, 4),
        target_hex=padded_hex(target_int, n),
        candidate_input_hex=padded_hex(bits_to_int(cand_bits), n),
        verified_output_hex=padded_hex(bits_to_int(verified_out_bits), n),
        target_hamming_error=hamming_err,
        target_verified=(hamming_err == 0),
        random_targets_tested=random_targets,
        random_targets_verified=rand_hits,
        motif_k3_bvb=motif_k3,
        motif_delta5=motif_d5,
        motif_seconds=round(motif_sec, 4) if motif_sec is not None else None,
        truth_cd_overlap=truth_overlap,
        truth_cd_total=truth_total,
    )


def write_exclusive_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as dest:
            json.dump(payload, dest, indent=2, sort_keys=True)
            dest.write("\n")
    except BaseException:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--circuit",
        type=Path,
        required=True,
        help="expanded mpmct1 circuit to audit",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="logical width n (default: total_wires // 4)",
    )
    parser.add_argument(
        "--output-start",
        type=int,
        default=None,
        help="first constrained output wire (default: n)",
    )
    parser.add_argument(
        "--target-hex",
        default="0x0",
        help="little-endian hex target on [output_start, output_start + n) (default: 0x0)",
    )
    parser.add_argument(
        "--random-targets",
        type=int,
        default=10,
        help="additional random output targets to invert and verify (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=999,
        help="RNG seed for random target checks (default: 999)",
    )
    parser.add_argument(
        "--max-swap-gap",
        type=int,
        default=32768,
        help="maximum gate distance between paired opposite-direction CNOTs (default: 32768)",
    )
    parser.add_argument(
        "--no-motifs",
        action="store_true",
        help="skip the helper-bracket motif census for faster inversion-only runs",
    )
    parser.add_argument(
        "--truth-sandwich",
        type=Path,
        default=None,
        help="optional stage-1 sandwich mpmct1 for diagnostic C+D triple-overlap reporting",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional new JSON report path (never overwrites an existing file)",
    )
    args = parser.parse_args(argv)

    target_int = int(args.target_hex, 16)
    result = audit_circuit(
        args.circuit,
        n=args.n,
        output_start=args.output_start,
        target_int=target_int,
        random_targets=args.random_targets,
        seed=args.seed,
        max_swap_gap=args.max_swap_gap,
        compute_motifs=not args.no_motifs,
        truth_sandwich_path=args.truth_sandwich,
    )
    record = asdict(result)
    if args.out is not None:
        write_exclusive_json(args.out, record)

    motif_str = ""
    if result.motif_k3_bvb is not None:
        motif_str = f" | motifs(k3_bvb={result.motif_k3_bvb}, delta5={result.motif_delta5})"
    truth_str = ""
    if result.truth_cd_overlap is not None:
        truth_str = f" | C+D(t,u,v)={result.truth_cd_overlap}/{result.truth_cd_total}"
    print(
        f"{args.circuit.name} | n={result.n} G={result.total_gates} | "
        f"swaps={result.swaps_applied}/{result.swaps_matched} "
        f"ports={result.data_port_identity}/{result.output_start + result.n} "
        f"seam={result.copy_seam_kind}({result.copy_seam_gates}) "
        f"C_rec={result.extracted_c_gates}(k2={result.extracted_c_k2_gates})"
        f"{truth_str}{motif_str} | "
        f"t={result.attack_seconds:.2f}s | "
        f"target_ok={result.target_verified} (HW={result.target_hamming_error}) | "
        f"rand={result.random_targets_verified}/{result.random_targets_tested}"
    )
    return 0 if result.target_verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
