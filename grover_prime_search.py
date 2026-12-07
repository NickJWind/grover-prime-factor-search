"""Prime-factor search with Grover's algorithm (Qiskit).

Searches for the prime factors of an integer N in 1..16 using an 8-qubit
circuit: a 4-qubit input register for N, a 3-qubit register encoding the six
candidate primes {2, 3, 5, 7, 11, 13}, and one oracle ancilla.

Running this file:
  1. builds the lookup-table oracle and simplifies it (cancels redundant X gates),
  2. verifies the oracle against classical factorisation for every N,
  3. runs Grover's search for every N and saves the output distributions.

Author: Nicholas Wind
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector

FIGURES = Path(__file__).parent / "figures"

# ---------------------------------------------------------------------------
# Registers and encoding
# ---------------------------------------------------------------------------
N_reg = QuantumRegister(4, "N")
F_reg = QuantumRegister(3, "F")
anc_reg = QuantumRegister(1, "anc")

N_qubits = list(N_reg)
F_qubits = list(F_reg)
ancilla = anc_reg[0]

PRIMES = [2, 3, 5, 7, 11, 13]

# Compressed encoding of the six candidate primes on the 3-qubit factor register.
# Codes 0b110 and 0b111 are unused.
prime_to_code = {2: 0b000, 3: 0b001, 5: 0b010, 7: 0b011, 11: 0b100, 13: 0b101}
code_to_prime = {v: k for k, v in prime_to_code.items()}


def int_to_bits_le(value: int, num_bits: int) -> str:
    """Little-endian bit string (index 0 = least significant bit)."""
    return format(value, f"0{num_bits}b")[::-1]


def pattern_to_N(pattern: int) -> int:
    """The 4-qubit pattern 0000 represents N = 16; all others are N itself."""
    return 16 if pattern == 0 else pattern


def N_to_pattern(N: int) -> int:
    return 0 if N == 16 else N


# ---------------------------------------------------------------------------
# Part (a): oracle  U_f |N>|p>|a> = |N>|p>|a XOR [p divides N]>
# ---------------------------------------------------------------------------
def add_marking_block(qc, N_qubits, F_qubits, ancilla, N_pattern, factor_code):
    """Flip the ancilla only on the basis state |N_pattern>|factor_code>."""
    N_bits = int_to_bits_le(N_pattern, 4)
    F_bits = int_to_bits_le(factor_code, 3)

    controls = []

    # Conjugate 0-bits with X so that every control fires on |1>.
    for bit, q in zip(N_bits, N_qubits):
        if bit == "0":
            qc.x(q)
        controls.append(q)

    for bit, q in zip(F_bits, F_qubits):
        if bit == "0":
            qc.x(q)
        controls.append(q)

    # Seven-controlled NOT onto the ancilla.
    qc.mcx(controls, ancilla)

    # Undo the X gates to restore the original basis.
    for bit, q in zip(F_bits, F_qubits):
        if bit == "0":
            qc.x(q)

    for bit, q in zip(N_bits, N_qubits):
        if bit == "0":
            qc.x(q)


def build_prime_factor_oracle() -> QuantumCircuit:
    """Lookup-table oracle: one marking block for every (N, p) with p | N."""
    qc = QuantumCircuit(N_reg, F_reg, anc_reg, name="U_f")

    for N_pattern in range(16):
        N_value = pattern_to_N(N_pattern)

        if N_value == 1:
            continue

        for p in PRIMES:
            if N_value % p == 0:
                add_marking_block(
                    qc, N_qubits, F_qubits, ancilla, N_pattern, prime_to_code[p]
                )

    return qc


def cancel_redundant_x(circ: QuantumCircuit) -> QuantumCircuit:
    """Remove adjacent X-X pairs on the same qubit (X^2 = I).

    Tracks a pending X per qubit and only emits it when another operation
    touches that qubit, so back-to-back X gates cancel out.
    """
    new = QuantumCircuit(*circ.qregs, *circ.cregs, name=circ.name)

    pending_x = {i: False for i in range(circ.num_qubits)}

    def qubit_index(q):
        return circ.find_bit(q).index

    for instruction in circ.data:
        op, qargs, cargs = instruction.operation, instruction.qubits, instruction.clbits

        if op.name == "x" and len(qargs) == 1:
            qi = qubit_index(qargs[0])
            pending_x[qi] = not pending_x[qi]
            continue

        # Flush pending Xs on any qubit this operation touches.
        for qi in {qubit_index(q) for q in qargs}:
            if pending_x[qi]:
                new.x(qi)
                pending_x[qi] = False

        new.append(op, qargs, cargs)

    # Emit any Xs still pending at the end of the circuit.
    for qi, flag in pending_x.items():
        if flag:
            new.x(qi)

    return new


oracle_raw = build_prime_factor_oracle()
oracle = cancel_redundant_x(oracle_raw)


def simulate_basis_case(N_value: int, prime: int):
    """Apply the oracle to |N>|code(p)>|1> and return the ancilla amplitudes."""
    if prime not in PRIMES:
        raise ValueError("prime must be in {2, 3, 5, 7, 11, 13}")

    qc = QuantumCircuit(N_reg, F_reg, anc_reg)

    N_bits = list(int_to_bits_le(N_to_pattern(N_value), 4))
    for bit, q in zip(N_bits, N_qubits):
        if bit == "1":
            qc.x(q)

    F_bits = list(int_to_bits_le(prime_to_code[prime], 3))
    for bit, q in zip(F_bits, F_qubits):
        if bit == "1":
            qc.x(q)

    qc.x(ancilla)  # ancilla in |1>

    qc.append(oracle.to_gate(), N_qubits + F_qubits + [ancilla])
    sv = Statevector.from_instruction(qc)

    def bits_to_index(bits):
        return sum(int(b) * (2**i) for i, b in enumerate(bits))

    amp0 = sv.data[bits_to_index(N_bits + F_bits + ["0"])]
    amp1 = sv.data[bits_to_index(N_bits + F_bits + ["1"])]
    return amp0, amp1


def classical_prime_factors(N):
    return [p for p in PRIMES if N % p == 0]


def quantum_marked_primes(N):
    """Primes for which the oracle flips the ancilla."""
    marked = []
    for p in PRIMES:
        amp0, amp1 = simulate_basis_case(N, p)
        if np.isclose(abs(amp0), 1.0, atol=1e-8) and np.isclose(abs(amp1), 0.0, atol=1e-8):
            marked.append(p)
    return marked


# ---------------------------------------------------------------------------
# Part (b): Grover search on the factor register
# ---------------------------------------------------------------------------
def diffuser_on_F(qc: QuantumCircuit, Fqs):
    """3-qubit diffuser H^3 X^3 (CCZ) X^3 H^3: reflect F about its mean amplitude."""
    for q in Fqs:
        qc.h(q)
        qc.x(q)

    # Multi-controlled Z on |111> via H-CCX-H.
    qc.h(Fqs[2])
    qc.ccx(Fqs[0], Fqs[1], Fqs[2])
    qc.h(Fqs[2])

    for q in Fqs:
        qc.x(q)
        qc.h(q)


def build_grover_circuit(N_value: int, num_iterations: int, measure: bool = False):
    if measure:
        cF = ClassicalRegister(3, "cF")
        qc = QuantumCircuit(N_reg, F_reg, anc_reg, cF, name=f"Grover_N{N_value}")
    else:
        qc = QuantumCircuit(N_reg, F_reg, anc_reg, name=f"Grover_N{N_value}")

    # 1. Load classical N into the N register.
    for bit, q in zip(int_to_bits_le(N_to_pattern(N_value), 4), N_qubits):
        if bit == "1":
            qc.x(q)

    # 2. Uniform superposition on the factor register.
    for q in F_qubits:
        qc.h(q)

    # 3. Ancilla in |->, so the oracle acts as a phase flip.
    qc.x(ancilla)
    qc.h(ancilla)

    # 4. Grover iterations: oracle then diffuser.
    Uf_gate = oracle.to_gate(label="U_f")
    for _ in range(num_iterations):
        qc.append(Uf_gate, N_qubits + F_qubits + [ancilla])
        diffuser_on_F(qc, F_qubits)

    # 5. Measure only the factor register.
    if measure:
        qc.measure(F_reg, cF)

    return qc


def optimal_grover_iterations(N_value: int) -> int:
    M = len(classical_prime_factors(N_value))
    if M == 0:
        return 0
    elif M == 1:
        return 2  # one solution: two iterations
    else:
        return 1  # two solutions: one iteration


def grover_output_distribution(N_value: int, shots: int = 1024):
    """Exact statevector probabilities on F, expressed as counts for `shots`."""
    k = optimal_grover_iterations(N_value)
    qc = build_grover_circuit(N_value, k, measure=False)

    probs = np.abs(Statevector.from_instruction(qc).data) ** 2

    prob_by_code = {code: 0.0 for code in range(8)}
    for idx, p in enumerate(probs):
        if p < 1e-12:
            continue
        bits = format(idx, "08b")[::-1]  # little-endian: N0..N3, F0..F2, anc
        code = int(bits[4:7][::-1], 2)
        prob_by_code[code] += p

    counts = {}
    for code, prob in prob_by_code.items():
        if code in code_to_prime:  # ignore unused codes
            counts[code_to_prime[code]] = int(round(prob * shots))
    return counts


def plot_all_outputs(shots: int = 1024, filename: str = "grover_outputs.png"):
    """4x4 grid of output distributions for N = 1..16."""
    fig, axes = plt.subplots(4, 4, figsize=(12, 10), sharey=True)

    for N, ax in zip(range(1, 17), axes.flat):
        counts = grover_output_distribution(N, shots)
        primes_sorted = sorted(counts)
        probs = [counts[p] / shots for p in primes_sorted]
        factors = classical_prime_factors(N)
        colours = ["tab:blue" if p in factors else "tab:gray" for p in primes_sorted]

        ax.bar([str(p) for p in primes_sorted], probs, color=colours)
        ax.set_title(f"N = {N}  (k = {optimal_grover_iterations(N)})")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)

    for ax in axes[:, 0]:
        ax.set_ylabel(r"$P(p)$")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"Prime candidate $p$")

    fig.suptitle("Grover output distributions (blue = true prime factor)")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)

    print("Raw oracle ops:  ", dict(oracle_raw.count_ops()))
    print("Clean oracle ops:", dict(oracle.count_ops()))

    oracle.draw("mpl", fold=-1, filename=str(FIGURES / "oracle.png"))
    build_grover_circuit(10, 1).draw(
        "mpl", fold=-1, filename=str(FIGURES / "grover_iteration_N10.png")
    )

    print("\nClassical vs oracle-marked prime factors")
    all_match = True
    for N in range(1, 17):
        classical = classical_prime_factors(N)
        quantum = quantum_marked_primes(N)
        all_match &= classical == quantum
        print(f"N = {N:2d}: classical = {str(classical):9s} oracle = {quantum}")
    print("Oracle matches classical factorisation for all N:", all_match)

    print("\nGrover summary over all N")
    for N in range(1, 17):
        k = optimal_grover_iterations(N)
        factors = classical_prime_factors(N)
        counts = grover_output_distribution(N, shots=1024)
        print(f"N = {N:2d}: factors = {str(factors):9s} k = {k}  counts = {counts}")

    plot_all_outputs()
    print(f"\nFigures saved to {FIGURES}")
