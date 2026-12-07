# QRNN: Hybrid Quantum-Classical Recurrent Neural Networks for NLP

A hybrid quantum-classical recurrent neural network (QRNN) built with **PyTorch** and **NVIDIA CUDA-Q**. A classical controller produces the rotation angles of a parameterised quantum circuit at every time step. The circuit's Pauli expectation values act as the recurrent hidden state.

The project explores one question: **can a small variational quantum circuit act as the recurrent cell of a sequence model for natural language tasks?**

It has two experiments:

| Experiment | Task | Dataset | Notebook / script |
|---|---|---|---|
| QRNN classifier | Binary sentiment classification | [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) | `QRNN.ipynb`, `QRNNOPT.py` |
| Hybrid Seq2Seq (QRNN-GLU decoder) | Abstractive summarisation | [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum) | `xsum.ipynb` |

> **Status:** research prototype from a university Neural Networks course project. The code runs end to end on a GPU-accelerated quantum simulator. The model has **not yet learned the tasks** (see [Results](#results)), and the sections below explain why and what comes next.

---

## Architecture

### QRNN cell (sentiment classification)

At each time step *t*:

1. The token is embedded with frozen **GloVe 100-d** vectors, followed by dropout.
2. A **classical controller** (a two-layer MLP with LeakyReLU) takes the previous quantum readout and the current embedding, and outputs the circuit angles **θₜ**.
3. A **variational circuit** runs with those angles. Each layer applies `RX`, `RY` and `RZ` to every qubit, then a ring of CNOTs.
4. The circuit is measured as the **⟨X⟩, ⟨Y⟩ and ⟨Z⟩ expectation of every qubit**, giving a 3·n-dimensional readout.
5. That readout becomes the input to the controller at the next step.

After the last token, a linear layer maps the final readout to a sentiment logit.

```mermaid
flowchart LR
    x["token xₜ"] --> E["GloVe embedding<br/>(frozen, 100-d)"]
    E --> C["Classical controller<br/>MLP → θₜ"]
    H["readout hₜ₋₁<br/>(3·n Pauli values)"] --> C
    C --> Q["Variational circuit<br/>RX·RY·RZ + CNOT ring<br/>× 2 layers"]
    Q --> M["Measure ⟨X⟩,⟨Y⟩,⟨Z⟩<br/>per qubit"]
    M --> Hn["readout hₜ"]
    Hn -. next step .-> H
    Hn -->|after last token| L["Linear classifier"] --> y["sentiment"]
```

For *n* qubits and *L* layers, the circuit has `3 · n · L` parameters per step, predicted fresh by the controller at every step. With the defaults (3 qubits, 2 layers), that is 18 angles in and 9 expectation values out.

### Gradients: parameter-shift rule

`ParamShiftFunction` is a custom `torch.autograd.Function`:

- **Forward:** `cudaq.observe` computes each Pauli expectation.
- **Backward:** the **parameter-shift rule** gives exact gradients:
  ∂⟨O⟩/∂θᵢ = ½ [⟨O⟩(θᵢ + π/2) − ⟨O⟩(θᵢ − π/2)]

The quantum circuit therefore plugs into ordinary PyTorch training (Adam, gradient clipping, LR scheduling) without any external quantum-ML library.

### Hybrid Seq2Seq (summarisation)

`xsum.ipynb` extends the idea to sequence-to-sequence generation:

- **Encoder:** classical bidirectional GRU
- **Attention:** Bahdanau (additive) attention
- **Decoder:** `QRNNGLUCell`, a gated recurrent cell. A 5-qubit variational circuit (⟨Z⟩ on each qubit) feeds both the GLU gates and the candidate state, alongside classical linear terms
- **Tokenisation:** SentencePiece; **evaluation:** ROUGE

---

## Repository structure

```
.
├── QRNN.ipynb                  # SST-2 QRNN, with saved training output (2 qubits)
├── QRNNOPT.py                  # Tuned SST-2 script (3 qubits, early stopping, LR scheduling)
├── xsum.ipynb                  # Hybrid Seq2Seq summariser with a QRNN-GLU decoder
├── best_qrnn_model_sst2.pt     # Saved SST-2 model weights
└── checkpoints/
    ├── best_qrnn_imdb.pt       # Saved IMDB model weights (training code not included)
    └── imdb_processed.pkl      # Preprocessed IMDB data
```

---

## Getting started

### Requirements

- Python 3.10+ (developed on 3.12)
- An NVIDIA GPU is **strongly recommended**. CUDA-Q uses the `nvidia` (cuStateVec) simulator on a GPU and falls back to the much slower `qpp-cpu` simulator otherwise.
- Linux, or WSL2 on Windows (CUDA-Q does not support native Windows)

### Installation

```bash
git clone https://github.com/SandraHany/QRNN.git
cd QRNN
pip install torch cudaq datasets numpy tqdm
# For the summarisation notebook:
pip install sentencepiece rouge-score
```

### Running

**Sentiment classification (SST-2):**

```bash
python QRNNOPT.py
```

or open `QRNN.ipynb` in Jupyter or Google Colab (GPU runtime).

On first run, the script downloads SST-2 from Hugging Face and the **GloVe 6B** embeddings (~820 MB) from Stanford NLP into `glove_data/`.

Main settings in `QRNNOPT.py`:

| Setting | Default | Notes |
|---|---|---|
| `n_qubits` | 3 | Simulation cost grows exponentially with qubits |
| `n_layers` | 2 | Circuit depth |
| `max_seq_length` | 8 | Tokens kept per sentence |
| `train_limit` / `val_limit` | 2000 / 350 | Subset sizes, for speed |
| `batch_size` | 32 | |
| `epochs` | 8 | With early stopping (patience 3) |
| `lr` | 2e-3 | Adam, with `ReduceLROnPlateau` |

**Summarisation (XSum):** open `xsum.ipynb`, set `RUN_MODE = "MINI"` for a quick smoke test on toy data or `"FULL"` for 10% of XSum, and run the cells in order.

---

## Results

### SST-2 sentiment classification

Saved run in `QRNN.ipynb` (2 qubits, 500 training samples, 8 tokens per sentence, 3 epochs, GPU simulator):

| Epoch | Train acc | Val acc | Time per epoch |
|---|---|---|---|
| 1 | 0.53 | 0.484 | ~9.7 min |
| 2 | 0.41 | 0.484 | ~9.6 min |
| 3 | 0.44 | 0.484 | ~9.6 min |

Validation accuracy stays at **48.4%, roughly chance level** for balanced binary classification. The model **has not yet learned the task**. The constant validation accuracy suggests it predicts the same class for every input.

### XSum summarisation

Only the **MINI smoke test** is recorded: training loss falls from 3.40 to 2.51 over 10 epochs on toy article–summary pairs. This confirms that gradients flow through the quantum decoder, but generated summaries are not yet meaningful. No full XSum ROUGE results are reported.

---

## Known limitations

Recording these honestly is part of the research. Each is a direction for the next iteration.

1. **No quantum memory between steps.** Each circuit starts from |0…0⟩. `prev_quantum_state` is passed along, but the circuit does not use it, so the only recurrent memory is the 3·n classical expectation values fed back to the controller. The hidden state is therefore very small (9 numbers with 3 qubits).
2. **Heavy truncation.** Keeping only 8 tokens per sentence discards much of the sentiment signal in SST-2.
3. **Small training subsets and few epochs**, chosen to keep simulation time manageable.
4. **Costly gradients.** Naive parameter-shift needs 2 × (parameters) × (observables) circuit evaluations **per sample, per time step**. That is 324 for the default 3-qubit setup, run in Python loops. This is the main reason training is slow.
5. **No classical baseline yet.** Without an LSTM or GRU of comparable parameter count trained under the same conditions, it is impossible to say whether the quantum cell helps, hurts or makes no difference.
6. **Simulation only.** Experiments run on a noiseless state-vector simulator, not real quantum hardware.

---

## Roadmap

- [ ] Add **classical baselines** (RNN, LSTM, GRU) with matched parameter counts and identical data
- [ ] **Diagnose the chance-level result:** check class balance of predictions, gradient magnitudes (barren plateaus) and readout variance
- [ ] Carry **genuine quantum state** across time steps, or use data re-uploading inside a single circuit
- [ ] Speed up gradients with **batched `cudaq.observe`** or adjoint differentiation, to allow longer sequences and full datasets
- [ ] Systematic study over **qubit count, circuit depth and entanglement pattern**
- [ ] Report full results on SST-2, IMDB and XSum, with multiple random seeds
- [ ] Evaluate under **realistic noise models**
