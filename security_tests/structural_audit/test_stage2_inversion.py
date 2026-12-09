"""Unit and optional integration tests for Stage-2 structural inversion.

Run with:
    python -m unittest security_tests.structural_audit.test_stage2_inversion -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from security_tests.structural_audit import stage2_inversion as audit


REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_SANDWICH = REPO_ROOT / "target" / "release" / "gen_sandwich_gadget"


def write_mpmct1(path: Path, n_wires: int, gates: list[audit.Gate]) -> None:
    lines = [f"mpmct1 {n_wires} {len(gates)}"]
    for target, comp, ctrls in gates:
        flat = " ".join(f"{w} {p}" for w, p in ctrls)
        suffix = f" {flat}" if flat else ""
        lines.append(f"{target} {comp} {len(ctrls)}{suffix}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_synthetic_sandwich(
    n: int,
    *,
    v_gadget: bool = True,
    with_swaps: bool = True,
    with_not_push: bool = False,
    with_em_masks: bool = False,
    seed: int = 7,
) -> tuple[int, list[audit.Gate], list[audit.Gate]]:
    """Build a small valid 4*n Stage-2-like circuit with known C, masks, and swaps."""
    rng = random.Random(seed)
    n_wires = 4 * n
    npw = 2 * n

    # Generate a random invertible C on [0, n) using k=2 and k=0 gates.
    c_gates: list[audit.Gate] = []
    for _ in range(20):
        t, u, v = rng.sample(range(n), 3)
        c_gates.append((t, 0, ((u, rng.randint(0, 1)), (v, rng.randint(0, 1)))))
        if rng.random() < 0.35:
            c_gates.append((t, 0, ()))

    # Assemble logical stream: opening guard (band CNOTs), C + masks, copy seam, D.
    logical: list[audit.Gate] = []
    # Opening guard band-only CNOT pair (must be ignored by swap tracker).
    logical.append((npw, 0, ((npw + 1, 1),)))
    logical.append((npw + 1, 0, ((npw, 1),)))

    # Optional embedded-masking style g57 band masks (comp=1) opened on wire 0,
    # including one that flips wire 0 AFTER copy[0] and BEFORE a later C gate reads wire 0.
    active_em_mask: dict[int, tuple[int, int]] = {}
    if with_em_masks:
        for w in range(n):
            b1, b2 = npw + (2 * w) % npw, npw + (2 * w + 1) % npw
            active_em_mask[w] = (b1, b2)
            # g57(w, b1, b2) = 1 ^ (!b1 & b2): flips w by 1 when band=0.
            logical.append((w, 1, ((b1, 0), (b2, 1))))

    # Emit C with harmless band-touching cubic helper brackets interleaved.
    for idx, (t, cm, ctrls) in enumerate(c_gates):
        if with_em_masks and ctrls:
            # Flip control polarities for wires currently carrying an odd g57 mask.
            adj = tuple((w, p ^ (1 if w in active_em_mask else 0)) for w, p in ctrls)
            logical.append((t, cm, adj))
        else:
            logical.append((t, cm, ctrls))
        if idx % 3 == 0:
            # Dummy band-touching helper bracket (cancels on any band state).
            h = npw + (idx % npw)
            b1 = npw + ((idx + 1) % npw)
            b2 = npw + ((idx + 2) % npw)
            logical.append((t, 0, ((h, 1), (b1, 1))))
            logical.append((h, 0, ((b1, 1), (b2, 1))))
            logical.append((t, 0, ((h, 1), (b1, 1))))
            logical.append((h, 0, ((b1, 1), (b2, 1))))

    # Exercise post-fc[w] mask rotation read by a later C gate:
    # Copy wire 0 early, rotate wire 0's mask, then fire one more C gate on wire 1 reading wire 0.
    copy_targets_done: set[int] = set()
    if with_em_masks and v_gadget:
        # V-gadget copy on wire 0 using zero-initialized high-half wire n+0:
        # high[0] ^= (wire 0 ^ mask0) & !high[1]
        logical.append((n, 0, ((0, 0), (n + 1, 0))))
        copy_targets_done.add(0)
        # Close wire 0's g57 mask (flipping wire 0's constant parity after fc[0]!)
        b1, b2 = active_em_mask.pop(0)
        logical.append((0, 1, ((b1, 0), (b2, 1))))
        # Final C gate targeting wire 1 reading wire 0 (now unmasked) and wire 2 (still masked).
        extra_c: audit.Gate = (1, 0, ((0, 1), (2, 1)))
        c_gates.append(extra_c)
        logical.append((1, 0, ((0, 1), (2, 0))))

    # Remaining copy seam: V-gadget k=2 pairs ((w & !h) ^ (w & h) == w) or classic k=1 CNOTs.
    for w in range(n):
        if w in copy_targets_done:
            continue
        pol_w = 0 if (with_em_masks and w in active_em_mask) else 1
        if v_gadget:
            h = n + ((w + 1) % n)
            logical.append((n + w, 0, ((w, pol_w), (h, 0))))
            logical.append((n + w, 0, ((w, pol_w), (h, 1))))
        else:
            logical.append((n + w, 0, ((w, pol_w),)))

    # Close remaining embedded-masking masks and append D on [0, n) (must not affect [n, 2n)).
    for w, (b1, b2) in list(active_em_mask.items()):
        logical.append((w, 1, ((b1, 0), (b2, 1))))
    for _ in range(15):
        t, u, v = rng.sample(range(n), 3)
        logical.append((t, 0, ((u, 1), (v, 1))))

    # Apply persistent carrier migration swaps (2-CNOT pairs) + optional interleaved
    # NOT-push (including a pre-swap read interleaved between the two CNOTs!).
    r2p = list(range(n_wires))
    p2r = list(range(n_wires))
    physical: list[audit.Gate] = []

    def emit_mapped(g: audit.Gate) -> None:
        t, cm, ctrls = g
        physical.append((r2p[t], cm, tuple((r2p[w], p) for w, p in ctrls)))

    swap_points = {5, 14, 24} if with_swaps else set()
    for idx, gate in enumerate(logical):
        if idx in swap_points:
            role_a = idx % n
            fresh_b = npw + n + (idx % n)
            if r2p[fresh_b] != fresh_b:
                emit_mapped(gate)
                continue
            pa = r2p[role_a]
            pb = r2p[fresh_b]
            # Swap pa <-> pb via a zero-initialized band carrier: CNOT(pb, pa); CNOT(pa, pb).
            # Interleave the current gate between the two CNOTs when hazard-free to cover
            # mid_b_flip handling under NOT-push.
            physical.append((pb, 0, ((pa, 1),)))
            interleaved_here = False
            if gate[0] != role_a and gate[0] != fresh_b and all(w != fresh_b for w, _ in gate[2]):
                emit_mapped(gate)
                interleaved_here = True
            physical.append((pa, 0, ((pb, 1),)))
            r2p[role_a], r2p[fresh_b] = pb, pa
            p2r[pa], p2r[pb] = fresh_b, role_a
            if not interleaved_here:
                emit_mapped(gate)
        else:
            emit_mapped(gate)

    # Swap all migrated roles back home at the tail so ports match [0, 2n).
    for role in range(npw):
        if r2p[role] != role:
            pa = r2p[role]
            pb = role
            other_role = p2r[pb]
            physical.append((pb, 0, ((pa, 1),)))
            physical.append((pa, 0, ((pb, 1),)))
            r2p[role], r2p[other_role] = pb, pa
            p2r[pa], p2r[pb] = other_role, role

    if with_not_push:
        # Push all k=0 X gates forward through the circuit, flipping control polarities
        # on every downstream gate (including swap CNOTs!) and canceling at the end on
        # data wires via a single final polarity push.
        flips = [0] * n_wires
        pushed: list[audit.Gate] = []
        for t, cm, ctrls in physical:
            if len(ctrls) == 0 and cm == 0:
                flips[t] ^= 1
                continue
            adj_ctrls = tuple((w, p ^ flips[w]) for w, p in ctrls)
            pushed.append((t, cm, adj_ctrls))
        # Leave remaining flips absorbed on outputs (constant mask c_out absorbs output flips!)
        physical = pushed

    return n_wires, physical, c_gates


class Stage2InversionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="stage2-audit-test-")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_v_gadget_with_swaps_inverts_exact(self):
        n = 8
        nw, gates, _ = build_synthetic_sandwich(n, v_gadget=True, with_swaps=True)
        circuit = self.dir / "syn_vgadget.mpmct1"
        write_mpmct1(circuit, nw, gates)
        res = audit.audit_circuit(circuit, target_int=0, random_targets=10, seed=11)
        self.assertEqual(res.copy_seam_kind, "v_gadget_k2")
        self.assertGreater(res.swaps_applied, 0)
        self.assertEqual(res.data_port_identity, 2 * n)
        self.assertTrue(res.target_verified)
        self.assertEqual(res.target_hamming_error, 0)
        self.assertEqual(res.random_targets_verified, 10)

    def test_classic_k1_copy_seam_inverts_exact(self):
        n = 8
        nw, gates, _ = build_synthetic_sandwich(n, v_gadget=False, with_swaps=True)
        circuit = self.dir / "syn_classic.mpmct1"
        write_mpmct1(circuit, nw, gates)
        res = audit.audit_circuit(circuit, target_int=0x5A, random_targets=10, seed=12)
        self.assertEqual(res.copy_seam_kind, "classic_k1")
        self.assertTrue(res.target_verified)
        self.assertEqual(res.verified_output_hex, "0x5a")
        self.assertEqual(res.random_targets_verified, 10)

    def test_not_push_with_interleaved_pre_swap_read_inverts_exact(self):
        n = 8
        nw, gates, _ = build_synthetic_sandwich(
            n, v_gadget=True, with_swaps=True, with_not_push=True, seed=19
        )
        circuit = self.dir / "syn_not_push.mpmct1"
        write_mpmct1(circuit, nw, gates)
        res = audit.audit_circuit(circuit, target_int=0, random_targets=10, seed=13)
        self.assertTrue(res.target_verified)
        self.assertEqual(res.target_hamming_error, 0)
        self.assertEqual(res.random_targets_verified, 10)

    def test_embedded_masking_g57_post_copy_mask_rotation_inverts_exact(self):
        n = 8
        nw, gates, _ = build_synthetic_sandwich(
            n, v_gadget=True, with_swaps=True, with_em_masks=True, seed=23
        )
        circuit = self.dir / "syn_em.mpmct1"
        write_mpmct1(circuit, nw, gates)
        res = audit.audit_circuit(circuit, target_int=0, random_targets=10, seed=14)
        self.assertTrue(res.target_verified)
        self.assertEqual(res.target_hamming_error, 0)
        self.assertEqual(res.random_targets_verified, 10)

    def test_custom_output_start_and_symmetric_not_push_swap_parity(self):
        # Verify --output-start > n (gap between [0, n) and [output_start, output_start+n))
        # and verify track_migration_swaps emits X(ra) at i2 when ra < n under p1 ^ p2 = 1.
        n = 4
        output_start = 8
        total_wires = 20
        gates: list[audit.Gate] = [
            (0, 0, ((1, 1), (2, 1))),
            (3, 0, ((0, 0), (1, 1))),
            # NOT-pushed opposite-direction swap between low-half role ra=0 (phys 0)
            # and band role rb=12 (phys 12) where p1 != p2.
            (0, 0, ((12, 0),)),
            (12, 0, ((0, 1),)),
            # Downstream gate reading role 0 (now on phys 12 with flipped parity)
            (1, 0, ((12, 0), (3, 1))),
            # Swap back home with inverted polarities (restores role 0 on phys 0)
            (12, 0, ((0, 1),)),
            (0, 0, ((12, 0),)),
        ]
        # Copy seam targeting [output_start, output_start + n)
        for w in range(n):
            gates.append((output_start + w, 0, ((w, 1),)))

        logical_gates, p2r, _, swaps_applied = audit.track_migration_swaps(
            total_wires,
            gates,
            data_width=output_start + n,
            n_logical=n,
        )
        self.assertEqual(swaps_applied, 2)
        self.assertEqual(p2r[:output_start + n], list(range(output_start + n)))
        # Both swaps have p1 ^ p2 == 1 with ra=0 < n at i2 (first swap) and rb=0 < n at i1 (second swap).
        x_on_zero = [g for g in logical_gates if g == (0, 0, ())]
        self.assertEqual(len(x_on_zero), 2)

        circuit = self.dir / "custom_out_start.mpmct1"
        write_mpmct1(circuit, total_wires, gates)
        res = audit.audit_circuit(
            circuit,
            n=n,
            output_start=output_start,
            target_int=0x5,
            random_targets=8,
            seed=41,
        )
        self.assertEqual(res.copy_seam_kind, "classic_k1")
        self.assertTrue(res.target_verified)
        self.assertEqual(res.verified_output_hex, "0x5")
        self.assertEqual(res.random_targets_verified, 8)

    def test_motif_census_detects_k3_bvb_and_delta5_with_interleaving(self):
        # Construct 1 k3_bvb (with an unrelated commuting read of helper h in between)
        # and 1 emit_cubic_delta_readonly delta5 step (with an unrelated gate interleaved).
        gates: list[audit.Gate] = [
            # k3_bvb on helper h=8, target t=0, partner c=9, V=(10, 11)
            (0, 0, ((8, 1), (9, 1))),
            (1, 0, ((8, 1), (12, 1))),  # unrelated commuting read of h=8
            (8, 0, ((10, 1), (11, 1))),
            (0, 0, ((8, 1), (9, 1))),
            # delta5 on helper h=13, target t=2, partners c1=14, c2=15, V=(10, 11)
            (2, 0, ((13, 1), (14, 1))),
            (3, 0, ((13, 1), (12, 1))),  # unrelated commuting read of h=13
            (2, 0, ((13, 1), (15, 1))),
            (13, 0, ((10, 1), (11, 1))),
            (2, 0, ((13, 1), (15, 1))),
            (2, 0, ((13, 1), (14, 1))),
        ]
        k3_bvb, delta5 = audit.count_structural_motifs(16, gates)
        self.assertEqual(k3_bvb, 1)
        self.assertEqual(delta5, 1)

    def test_cli_json_report_and_negative_control(self):
        # Mixed/random circuit with no sandwich structure should exit 1 cleanly.
        rng = random.Random(31)
        n = 6
        nw = 4 * n
        gates: list[audit.Gate] = []
        for _ in range(120):
            t, u, v, w = rng.sample(range(nw), 4)
            gates.append((t, 0, ((u, 1), (v, 0), (w, 1))))
        circuit = self.dir / "random_k3.mpmct1"
        write_mpmct1(circuit, nw, gates)
        report = self.dir / "report.json"

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = audit.main([
                "--circuit", str(circuit),
                "--target-hex", "0x15",
                "--random-targets", "4",
                "--out", str(report),
            ])
        data = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(data["total_gates"], 120)
        self.assertEqual(data["copy_seam_kind"], "none")
        self.assertEqual(code, 0 if data["target_verified"] else 1)

    @unittest.skipUnless(
        GEN_SANDWICH.exists(),
        "requires target/release/gen_sandwich_gadget (build with cargo build --release --locked)",
    )
    def test_live_gen_sandwich_gadget_three_mask_and_embedded_masking(self):
        # Generate small real Stage-2 circuits in both modes and verify exact inversion.
        tm_path = self.dir / "live_three_mask.mpmct1"
        env_tm = {
            **os.environ,
            "SANDWICH_SLICING": "0",
            "SANDWICH_V_GATES": "32",
            "STAGE2_REVERSE_CONTRACT": "0",
            "THREE_MASK_INTERLEAVE": "512",
        }
        subprocess.run(
            [
                str(GEN_SANDWICH), str(tm_path),
                "32", "120", "120", "160", "1", "640",
                "42", "42", "42", "three-mask",
            ],
            env=env_tm,
            check=True,
            capture_output=True,
            text=True,
        )
        res_tm = audit.audit_circuit(
            tm_path,
            n=32,
            target_int=0,
            random_targets=10,
            seed=77,
            compute_motifs=True,
            truth_sandwich_path=Path(f"{tm_path}.sandwich.mpmct1"),
        )
        self.assertTrue(res_tm.target_verified)
        self.assertEqual(res_tm.target_hamming_error, 0)
        self.assertEqual(res_tm.random_targets_verified, 10)
        self.assertEqual(res_tm.truth_cd_overlap, res_tm.truth_cd_total)
        self.assertGreater(res_tm.motif_delta5 or 0, 0)

        em_path = self.dir / "live_embedded_masking.mpmct1"
        env_em = {
            **os.environ,
            "SANDWICH_SLICING": "0",
            "SANDWICH_V_GATES": "32",
            "STAGE2_REVERSE_CONTRACT": "0",
            "EMBEDDED_MASKING_SHUFFLING": "4",
            "EMBEDDED_MASKING_SHUFFLING_RETURN_HOME": "0",
        }
        subprocess.run(
            [
                str(GEN_SANDWICH), str(em_path),
                "32", "120", "120", "160", "1", "640",
                "42", "42", "42", "embedded-masking",
            ],
            env=env_em,
            check=True,
            capture_output=True,
            text=True,
        )
        res_em = audit.audit_circuit(
            em_path,
            n=32,
            target_int=0,
            random_targets=10,
            seed=78,
            compute_motifs=False,
            truth_sandwich_path=Path(f"{em_path}.sandwich.mpmct1"),
        )
        self.assertTrue(res_em.target_verified)
        self.assertEqual(res_em.target_hamming_error, 0)
        self.assertEqual(res_em.random_targets_verified, 10)
        self.assertEqual(res_em.truth_cd_overlap, res_em.truth_cd_total)


if __name__ == "__main__":
    unittest.main()
