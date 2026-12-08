
import numpy as np
import json
import urllib.request
import urllib.error
from collections import Counter


# ==========================================
# QAI - QUANTUM AI ANALYZER
# ==========================================

class QuantumAI:

    def __init__(self, qubits=2):
        if qubits < 1 or qubits > 20:
            raise ValueError("Количество кубитов: от 1 до 20")

        self.n = qubits
        self.dim = 2 ** qubits

        # Начальное состояние |000...0>
        self.state = np.zeros(self.dim, dtype=complex)
        self.state[0] = 1.0

        self.history = []

        self.gates = {
            "H": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
            "X": np.array([[0, 1], [1, 0]]),
            "Y": np.array([[0, -1j], [1j, 0]]),
            "Z": np.array([[1, 0], [0, -1]]),
            "S": np.array([[1, 0], [0, 1j]]),
            "T": np.diag([1, np.exp(1j * np.pi / 4)])
        }

    # --------------------------------------
    # SINGLE QUBIT GATES
    # --------------------------------------

    def single_gate(self, matrix, qubit):
        self.check_qubit(qubit)

        mask = 1 << (self.n - 1 - qubit)
        new_state = self.state.copy()

        for i in range(self.dim):
            if i & mask:
                continue

            j = i | mask
            a, b = self.state[i], self.state[j]

            new_state[i] = matrix[0, 0] * a + matrix[0, 1] * b
            new_state[j] = matrix[1, 0] * a + matrix[1, 1] * b

        self.state = new_state

    def rx(self, q, angle):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        self.single_gate(
            np.array([[c, -1j*s], [-1j*s, c]]), q
        )

    def ry(self, q, angle):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        self.single_gate(
            np.array([[c, -s], [s, c]]), q
        )

    def rz(self, q, angle):
        matrix = np.diag([
            np.exp(-1j * angle / 2),
            np.exp(1j * angle / 2)
        ])
        self.single_gate(matrix, q)

    # --------------------------------------
    # TWO QUBIT GATES
    # --------------------------------------

    def cx(self, control, target):
        self.check_qubit(control)
        self.check_qubit(target)

        if control == target:
            raise ValueError("Control и target должны отличаться")

        c_mask = 1 << (self.n - 1 - control)
        t_mask = 1 << (self.n - 1 - target)

        new_state = self.state.copy()

        for i in range(self.dim):
            if (i & c_mask) and not (i & t_mask):
                j = i | t_mask
                new_state[i] = self.state[j]
                new_state[j] = self.state[i]

        self.state = new_state

    def cz(self, control, target):
        c_mask = 1 << (self.n - 1 - control)
        t_mask = 1 << (self.n - 1 - target)

        for i in range(self.dim):
            if (i & c_mask) and (i & t_mask):
                self.state[i] *= -1

    def swap(self, q1, q2):
        self.check_qubit(q1)
        self.check_qubit(q2)

        if q1 == q2:
            return

        m1 = 1 << (self.n - 1 - q1)
        m2 = 1 << (self.n - 1 - q2)

        new_state = np.zeros_like(self.state)

        for i in range(self.dim):
            b1 = bool(i & m1)
            b2 = bool(i & m2)

            j = i
            if b1 != b2:
                j ^= m1 | m2

            new_state[j] = self.state[i]

        self.state = new_state

    # --------------------------------------
    # CIRCUIT INTERPRETER
    # --------------------------------------

    def execute(self, source):
        self.history = []

        for line_number, line in enumerate(source.splitlines(), 1):
            line = line.split("#")[0].strip()

            if not line:
                continue

            parts = line.replace(",", " ").split()
            gate = parts[0].upper()

            try:
                if gate in self.gates:
                    self.single_gate(
                        self.gates[gate], int(parts[1])
                    )

                elif gate in ("RX", "RY", "RZ"):
                    q = int(parts[1])
                    angle = float(parts[2])

                    {
                        "RX": self.rx,
                        "RY": self.ry,
                        "RZ": self.rz
                    }[gate](q, angle)

                elif gate in ("CX", "CNOT"):
                    self.cx(int(parts[1]), int(parts[2]))

                elif gate == "CZ":
                    self.cz(int(parts[1]), int(parts[2]))

                elif gate == "SWAP":
                    self.swap(int(parts[1]), int(parts[2]))

                elif gate == "RESET":
                    self.state[:] = 0
                    self.state[0] = 1

                else:
                    raise ValueError(f"Unknown gate: {gate}")

                self.history.append(line)

            except (IndexError, ValueError) as error:
                raise ValueError(
                    f"Ошибка в строке {line_number}: {line}: {error}"
                ) from error

        return self.analyze()

    def check_qubit(self, q):
        if not isinstance(q, int) or not 0 <= q < self.n:
            raise ValueError(f"Недопустимый кубит: {q}")

    # --------------------------------------
    # QUANTUM ANALYSIS
    # --------------------------------------

    def probabilities(self):
        result = {}

        for i, amplitude in enumerate(self.state):
            p = float(abs(amplitude) ** 2)

            if p > 1e-12:
                key = format(i, f"0{self.n}b")
                result[key] = round(p, 8)

        return result

    def measure(self, shots=1000):
        probabilities = np.abs(self.state) ** 2
        probabilities /= probabilities.sum()

        outcomes = np.random.choice(
            self.dim,
            size=shots,
            p=probabilities
        )

        counts = Counter(
            format(i, f"0{self.n}b") for i in outcomes
        )

        return dict(counts)

    def entropy(self):
        p = np.abs(self.state) ** 2
        p = p[p > 1e-12]

        return float(-np.sum(p * np.log2(p)))

    def entanglement(self, qubit=0):
        self.check_qubit(qubit)

        # Reduced density matrix для одного кубита
        tensor = self.state.reshape([2] * self.n)
        matrix = np.moveaxis(tensor, qubit, 0).reshape(2, -1)

        rho = matrix @ matrix.conj().T
        eigenvalues = np.linalg.eigvalsh(rho)
        eigenvalues = np.clip(eigenvalues.real, 0, 1)

        eigenvalues = eigenvalues[eigenvalues > 1e-12]

        return float(-np.sum(
            eigenvalues * np.log2(eigenvalues)
        ))

    def analyze(self):
        return {
            "qubits": self.n,
            "state": [
                [round(float(a.real), 6),
                 round(float(a.imag), 6)]
                for a in self.state
            ],
            "probabilities": self.probabilities(),
            "entropy": round(self.entropy(), 6),
            "qubit_entanglement": {
                str(q): round(self.entanglement(q), 6)
                for q in range(self.n)
            },
            "gates_executed": self.history
        }

    # --------------------------------------
    # AI INTERPRETER (OLLAMA)
    # --------------------------------------

    def ask_ai(self, model="qwen2.5:3b"):
        data = self.analyze()

        prompt = f"""
        Ты эксперт по квантовым вычислениям.

        Проанализируй квантовую цепь.

        Данные симуляции:
        {json.dumps(data, ensure_ascii=False, indent=2)}

        Объясни:
        1. Как работает цепь.
        2. Какие квантовые состояния получены.
        3. Что означают вероятности.
        4. Есть ли квантовая запутанность.
        5. Какие математические эффекты наблюдаются.
        6. Какие улучшения возможны.

        Не придумывай результаты, которых нет в данных.
        """

        payload = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False
        }).encode("utf-8")

        request = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read())

            return result.get("response", "ИИ не вернул ответ")

        except (urllib.error.URLError, TimeoutError) as error:
            return f"ИИ недоступен. Проверь Ollama: {error}"


# ==========================================
# EXAMPLE
# ==========================================

if __name__ == "__main__":

    qc = QuantumAI(qubits=2)

    circuit = """
    # Создание суперпозиции
    H 0

    # Создание запутанности
    CX 0 1
    """

    result = qc.execute(circuit)

    print("\n=== QUANTUM ANALYSIS ===")
    print(json.dumps(result, indent=4, ensure_ascii=False))

    print("\n=== MEASUREMENT ===")
    print(qc.measure(shots=1000))

    print("\n=== AI INTERPRETATION ===")
    print(qc.ask_ai())
