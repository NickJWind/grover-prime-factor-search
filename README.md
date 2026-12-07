# Prime-Factor Search with Grover's Algorithm

An 8-qubit Qiskit implementation of Grover's search that finds the prime factors of any integer N from 1 to 16. It includes a custom phase oracle, a gate-level simplification pass, and exhaustive verification against classical factorisation.

![Grover output distributions for N = 1 to 16](assets/grover_outputs.png)

## Overview

| Register | Qubits | Purpose |
|---|---|---|
| `N` | 4 | Input integer (`0000` encodes N = 16, so no fifth qubit is needed) |
| `F` | 3 | Candidate prime, compressed encoding of {2, 3, 5, 7, 11, 13} |
| `anc` | 1 | Oracle ancilla, prepared in \|−⟩ for phase kickback |

The search runs over the factor register only. With the ancilla in |−⟩, the oracle

$$U_f\,|N\rangle|p\rangle|a\rangle = |N\rangle|p\rangle|a \oplus [\,p \mid N\,]\rangle$$

becomes a phase flip on every candidate that divides N. A 3-qubit diffuser then amplifies those candidates.

## Highlights

- **Compressed prime encoding.** The six possible prime factors of 1–16 are mapped onto 3 qubits rather than one qubit per prime, so the whole circuit fits in 8 qubits.
- **Lookup-table oracle.** For each (N, p) with p | N, a marking block conjugates the zero-bits with X and applies one 7-controlled NOT onto the ancilla.
- **Gate simplification pass.** `cancel_redundant_x` tracks pending X gates per qubit and drops adjacent X·X pairs (X² = I). This cuts the oracle from **162 X gates to 56**, with the same 20 multi-controlled X gates and identical behaviour.
- **Exhaustive verification.** For every N and every candidate prime, the oracle's action on the basis state |N⟩|p⟩|1⟩ is simulated and compared with classical factorisation. All 16 inputs match exactly.
- **Iteration count chosen per case.** k = 0 for N = 1 (no factors), k = 2 for one factor, k = 1 for two factors.

## Results

Exact statevector simulation, marginalised onto the factor register:

| Case | Example | Grover iterations | Result |
|---|---|---|---|
| One prime factor | N = 2, 3, 4, 5, 7, 8, 9, 11, 13, 16 | 2 | Correct prime with P ≈ 0.95 |
| Two prime factors | N = 6, 10, 12, 14, 15 | 1 | P ≈ 0.5 on each true factor, ≈ 0 elsewhere |
| No prime factors | N = 1 | 0 | Uniform: 1/8 on each code (two codes are unused) |

The factor register holds 8 basis states, of which 6 are valid primes. These figures are what Grover's formula gives for a search space of 8: with one marked state, two iterations give sin²(5θ) ≈ 0.945, where sin θ = 1/√8; with two marked states, one iteration rotates fully onto them.

| Oracle U_f (after X cancellation) | One Grover iteration, N = 10 |
|---|---|
| ![Oracle](assets/oracle.png) | ![Grover iteration](assets/grover_iteration_N10.png) |

## Limitations and scaling

This is a teaching-scale demonstration, not a practical factoring method. The oracle is a lookup table, so its size grows with the number of (N, p) pairs and soon becomes too deep for noisy hardware. A scalable oracle would compute N mod p reversibly (adders, comparators, controlled subtraction) and apply a single phase flip when the remainder is zero. That approach needs a number of gates polynomial in log N. See Part (c) of the report for the full discussion.

## Running it

```bash
pip install -r requirements.txt
python grover_prime_search.py
```

The script prints the oracle gate counts, the oracle-versus-classical verification table and the Grover output for every N. It saves the circuit diagrams and the output grid to `figures/`.

## Repository contents

```
grover_prime_search.py    Oracle, X-cancellation pass, Grover circuit, verification and plots
report/                   Full write-up (PDF): derivations, verification tables, discussion
assets/                   Figures used in this README
requirements.txt
```

## Background

This project started as an assessment for *ELEC4605 Quantum Devices and Computers* at UNSW Sydney (2025). The code was originally written in a Jupyter notebook and has been tidied into a single runnable script.

## Author

Nicholas Wind, Quantum Engineering (BE Hons), UNSW Sydney
