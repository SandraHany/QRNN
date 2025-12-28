#!/usr/bin/env python
# coding: utf-8

# In[12]:


import torch
print(torch.cuda.is_available())


# In[13]:


import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict
import os
import math
import time
import pathlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# CUDA-Q
import cudaq
from cudaq import spin


# In[14]:


class ParamShiftFunction(torch.autograd.Function):
    """
    Autograd Function that computes forward via cudaq.observe and backward via
    naive parameter-shift. Attach these attrs to ParamShiftFunction before use:
      - kernel
      - param_count
      - num_qubits
      - observables  (list of spin operators or spin terms)
      - device
    """

    @staticmethod
    def forward(ctx, params_tensor):
        ctx.save_for_backward(params_tensor)
        kernel = ParamShiftFunction.kernel
        observables = ParamShiftFunction.observables
        device = ParamShiftFunction.device

        single_input = False
        if params_tensor.dim() == 1:
            params_list = [params_tensor.detach().cpu().numpy().tolist()]
            single_input = True
        else:
            params_list = [p.detach().cpu().numpy().tolist() for p in params_tensor]

        results = []
        for pvals in params_list:
            out_vec = []
            for obs in observables:
                res = cudaq.observe(kernel, obs, *pvals)
                out_vec.append(float(res.expectation()))
            results.append(out_vec)

        out = torch.tensor(results, dtype=torch.float32, device=device)
        if single_input:
            out = out.squeeze(0)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        params_tensor, = ctx.saved_tensors
        kernel = ParamShiftFunction.kernel
        param_count = ParamShiftFunction.param_count
        observables = ParamShiftFunction.observables
        device = ParamShiftFunction.device

        shift = math.pi / 2.0

        single_input = False
        if params_tensor.dim() == 1:
            params_list = [params_tensor.detach().cpu().numpy().tolist()]
            grad_out_list = [grad_output.detach().cpu().numpy().tolist()]
            single_input = True
        else:
            params_list = [p.detach().cpu().numpy().tolist() for p in params_tensor]
            grad_out_list = [g.detach().cpu().numpy().tolist() for g in grad_output]

        grads = []
        for pvals, g_out in zip(params_list, grad_out_list):
            grad_params = [0.0] * param_count
            base_p = pvals
            for i in range(param_count):
                p_plus = base_p.copy()
                p_minus = base_p.copy()
                p_plus[i] += shift
                p_minus[i] -= shift
                out_plus = []
                out_minus = []
                for obs in observables:
                    r_plus = cudaq.observe(kernel, obs, *p_plus)
                    r_minus = cudaq.observe(kernel, obs, *p_minus)
                    out_plus.append(float(r_plus.expectation()))
                    out_minus.append(float(r_minus.expectation()))
                dfi = 0.0
                for k, (fp, fm) in enumerate(zip(out_plus, out_minus)):
                    dfdtheta = 0.5 * (fp - fm)
                    dfi += g_out[k] * dfdtheta
                grad_params[i] = dfi
            grads.append(grad_params)

        grads_t = torch.tensor(grads, dtype=torch.float32, device=device)
        if single_input:
            grads_t = grads_t.squeeze(0)
        return grads_t


# In[15]:


# Cell 1 - imports and run mode


# Notebook run mode: "MINI" for quick smoke-tests, "FULL" for larger training
# Set this before running the training cell
RUN_MODE = "MINI"   # "MINI" or "FULL"

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
# set cudaq target: use nvidia target for GPU if available, otherwise CPU backend
if device.type == "cuda":
    try:
        cudaq.set_target("nvidia")
    except Exception:
        cudaq.set_target("qpp-cpu")
else:
    cudaq.set_target("qpp-cpu")
print("cudaq target:", cudaq.get_target())


# In[16]:


class ClassicalFeedforward(nn.Module):
    def __init__(self, input_dim, output_dim,hidden_dim):
        super().__init__()
        self.W1 = nn.Linear(input_dim,hidden_dim) 
        self.W2 = nn.Linear(hidden_dim, output_dim) 
        
    def forward(self,prev_output: torch.Tensor, input_embedding: torch.Tensor) -> torch.Tensor:
        u_t = torch.cat([prev_output, input_embedding],dim=1)
        v_t = F.leaky_relu( self.W1(u_t) , negative_slope=0.01)
        theta_t = self.W2(v_t)
        return theta_t
        


# In[17]:


class Ansatz(nn.Module):
    def __init__(self, n_qubits, n_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_params = self.n_layers * self.n_qubits * 3
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Build the parameterized kernel once
        self.kernel = self._build_rotation_ansatz()
        
        # Create observables for Pauli measurements (X, Y, Z on each qubit)
        self.observables = self._create_observables()
        
        # Set up ParamShiftFunction attributes
        ParamShiftFunction.kernel = self.kernel
        ParamShiftFunction.param_count = self.n_params
        ParamShiftFunction.num_qubits = self.n_qubits
        ParamShiftFunction.observables = self.observables
        ParamShiftFunction.device = self.device
    
    def _build_rotation_ansatz(self):
        """Build parameterized quantum circuit"""
        param_count = self.n_params
        make_args = tuple([float] * param_count)
        kernel_and_params = cudaq.make_kernel(*make_args)
        kernel = kernel_and_params[0]
        param_handles = kernel_and_params[1:]
        
        qv = kernel.qalloc(self.n_qubits)
        
        idx = 0
        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                kernel.rx(parameter=param_handles[idx], target=qv[q])
                idx += 1
                kernel.ry(parameter=param_handles[idx], target=qv[q])
                idx += 1
                kernel.rz(parameter=param_handles[idx], target=qv[q])
                idx += 1
            
            for q in range(self.n_qubits - 1):
                kernel.cx(control=qv[q], target=qv[q + 1])
            kernel.cx(control=qv[self.n_qubits - 1], target=qv[0])
        
        return kernel
    
    def _create_observables(self):
        """Create Pauli observables (X, Y, Z) for each qubit"""
        observables = []
        for qubit_idx in range(self.n_qubits):
            observables.append(spin.x(qubit_idx))
            observables.append(spin.y(qubit_idx))
            observables.append(spin.z(qubit_idx))
        return observables
    
    def forward(self, thetas, prev_quantum_state):
        """
        Forward pass using parameter shift for gradients.
        
        Args:
            thetas: [batch, n_params] parameter tensor
            prev_quantum_state: Not used (kept for compatibility)
            
        Returns:
            expectations: [batch, 3*n_qubits] Pauli expectation values
        """
        # Use ParamShiftFunction to compute expectations with gradients
        expectations = ParamShiftFunction.apply(thetas)
        return expectations


# In[18]:


class ReadoutPauliExpectations(nn.Module):
    def __init__(self, n_qubits: int):
        super().__init__()
        self.n_qubits = n_qubits
        self.readout_dim = 3 * n_qubits
    
    def forward(self, quantum_state: torch.Tensor) -> torch.Tensor:
        """
        Identity function - expectations are already computed by Ansatz.
        
        Args:
            quantum_state: [batch, 3*n_qubits] Pauli expectations
            
        Returns:
            readouts: [batch, 3*n_qubits] same tensor
        """
        return quantum_state


# In[19]:


class Classifier(nn.Module):
    def __init__(self,input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim,num_classes) 
        
    def forward(self, x):
        x = self.fc(x)
        return x


# In[20]:


class QRNN(nn.Module):
    def __init__(self, weights_matrix, dropout, hidden_dim, n_qubits, device):
        super().__init__()
        
        # 1. Load the GloVe weights here
        num_embeddings, embed_dim = weights_matrix.size()
        self.embedding = nn.Embedding.from_pretrained(weights_matrix, freeze=True)
        
        self.dropout = nn.Dropout(dropout)
        
        # Calculate correct number of parameters for rotation ansatz
        n_layers = 2  
        ansatz_params = n_layers * n_qubits * 3
        
        # 2. Use the embed_dim from GloVe (which is 100 in your code)
        self.controller = ClassicalFeedforward(
            (3 * n_qubits) + embed_dim, 
            ansatz_params,  
            hidden_dim
        )
        self.ansatz = Ansatz(n_qubits=n_qubits, n_layers=n_layers)  # Pass n_layers
        self.device = device
        self.pauli_readout = ReadoutPauliExpectations(n_qubits=n_qubits)
        
    def forward(self, input_sequence: torch.Tensor, prev_pauli_output: torch.Tensor, prev_quantum_state: torch.Tensor):
        batch_size, seq_len = input_sequence.shape
        for t in range(seq_len):
            x_t = self.embedding(input_sequence[:, t])
            x_t = self.dropout(x_t)
            theta_t = self.controller(prev_pauli_output, input_embedding=x_t)
            quantum_state_t = self.ansatz(theta_t, prev_quantum_state)
            pauli_output_t = self.pauli_readout(quantum_state_t)
            prev_pauli_output = pauli_output_t
            prev_quantum_state = quantum_state_t
        return pauli_output_t


# In[21]:


class QRNNwithClassifier(nn.Module):
    def __init__(self, weights_matrix, dropout, hidden_dim, n_qubits, num_classes, device, batch_size):
        super().__init__()
        # Pass the weights_matrix directly to the inner QRNN
        self.qrnn = QRNN(
            weights_matrix=weights_matrix, 
            dropout=dropout, 
            hidden_dim=hidden_dim, 
            n_qubits=n_qubits, 
            device=device
        )
        self.classifier = Classifier(3 * n_qubits, num_classes)
        self.batch_size = batch_size
        self.n_qubits = n_qubits
        self.device = device
    def forward(self,input_sequence):
        state_dim = 2 ** self.n_qubits

        initial_quantum_state = torch.zeros(
            self.batch_size, state_dim, 
            dtype=torch.complex64, 
            device=self.device
        ).to(self.device)
        initial_quantum_state[:, 0] = 1.0 + 0.0j
        
        initial_readout = torch.zeros(
            (self.batch_size, 3*self.n_qubits),  
            dtype=torch.float32,
            device=self.device
        ).to(self.device)

        
        final_qrnn_output = self.qrnn(input_sequence = input_sequence, prev_pauli_output=initial_readout, prev_quantum_state=initial_quantum_state)
        class_outputs = self.classifier(final_qrnn_output)
        return class_outputs
        


# In[22]:


import torch, torch.nn as nn, torch.optim as optim, os, zipfile, urllib.request, time
import numpy as np
from datasets import load_dataset
from collections import Counter
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_qubits = 3              # Reduced from 4 → 2x faster quantum ops
controller_hidden_dim = 64
num_classes = 1 
epochs = 8                # Reduced from 10 (faster convergence with higher LR)
batch_size = 32           
max_seq_length = 8        # Add truncation for speed
train_limit = 2000        # Reduced from 3000 → 33% faster
val_limit = 350           # Slightly increased for stable metrics

# 2. DATA LOADING & VOCAB
dataset = load_dataset("stanfordnlp/sst2")
def basic_tokenizer(text): return text.lower().split()

word_counts = Counter()
for example in dataset['train']:
    word_counts.update(basic_tokenizer(example['sentence']))

vocab = {word: i+2 for i, (word, _) in enumerate(word_counts.most_common(5000))}
vocab["<pad>"], vocab["<unk>"] = 0, 1

# Updated encoding WITH truncation for speed
def encode_and_truncate(text): 
    tokens = [vocab.get(word, 1) for word in basic_tokenizer(text)]
    return tokens[:max_seq_length]  # Add truncation back

# 3. GLOVE LOADING
glove_dir, glove_zip = "glove_data", "glove.6B.zip"
if not os.path.exists(glove_dir):
    os.makedirs(glove_dir)
    if not os.path.exists(glove_zip):
        print("Downloading GloVe embeddings...")
        urllib.request.urlretrieve("https://nlp.stanford.edu/data/glove.6B.zip", glove_zip)
    with zipfile.ZipFile(glove_zip, 'r') as z: z.extractall(glove_dir)

embeddings_index = {}
with open(os.path.join(glove_dir, 'glove.6B.100d.txt'), encoding='utf-8') as f:
    for line in f:
        v = line.split()
        embeddings_index[v[0]] = np.asarray(v[1:], dtype='float32')

weights_matrix = torch.zeros((len(vocab), 100))
for word, i in vocab.items():
    if word in embeddings_index: 
        weights_matrix[i] = torch.from_numpy(embeddings_index[word])
    else: 
        weights_matrix[i] = torch.randn(100) * 0.1

# 4. DATASETS with optimized sizes
class FastSST2Dataset(Dataset):
    def __init__(self, split, limit): 
        self.data = dataset[split].select(range(min(limit, len(dataset[split]))))
    def __len__(self): 
        return len(self.data)
    def __getitem__(self, i): 
        return torch.tensor(encode_and_truncate(self.data[i]['sentence'])), self.data[i]['label']

def collate_fn(batch):
    texts, labels = zip(*batch)
    return pad_sequence(texts, batch_first=True, padding_value=0), torch.tensor(labels)

train_loader = DataLoader(
    FastSST2Dataset('train', train_limit), 
    batch_size=batch_size, 
    shuffle=True, 
    collate_fn=collate_fn,
    drop_last=True,       # Keep for hardcoded batch_size
    num_workers=0,        # Parallel data loading
    pin_memory=True       # Faster CPU→GPU transfer
)
val_loader = DataLoader(
    FastSST2Dataset('validation', val_limit), 
    batch_size=batch_size, 
    collate_fn=collate_fn,
    drop_last=True,
    num_workers=0,
    pin_memory=True
)

# 5. MODEL STRUCTURE
model = QRNNwithClassifier(
    weights_matrix=weights_matrix, 
    dropout=0.3,          # Slightly increased regularization
    hidden_dim=controller_hidden_dim, 
    n_qubits=n_qubits, 
    num_classes=num_classes, 
    device=device,
    batch_size=batch_size  # Keep since you're using drop_last=True
).to(device)

# 6. OPTIMIZED TRAINING LOOP
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=2e-3)  # Higher LR for small gradients
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

best_acc = 0
patience_counter = 0
max_patience = 3  # Early stopping

print(f"Training on {train_limit} samples, max_length={max_seq_length}, n_qubits={n_qubits}")
print(f"Expected speedup: ~3-4x faster than original settings\n")

for epoch in range(epochs):
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    
    train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
    for batch_idx, (texts, labels) in enumerate(train_pbar):
        texts, labels = texts.to(device), labels.to(device).float()
        optimizer.zero_grad()
        
        logits = model(texts).squeeze() 
        loss = criterion(logits, labels)
        loss.backward()
        
        # Gradient clipping for stability
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        
        # Only print gradient every 10 batches to avoid spam
        if batch_idx % 10 == 0:
            print(f"\nGradient norm: {grad_norm:.4f}")
        
        optimizer.step()
        
        preds = (torch.sigmoid(logits) > 0.5).float()
        acc = (preds == labels).sum().item() / labels.size(0)
        
        train_loss += loss.item()
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)
        
        train_pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.3f}", grad=f"{grad_norm:.3f}")

    # Validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for texts, labels in val_loader:
            texts, labels = texts.to(device), labels.to(device).float()
            logits = model(texts).squeeze()
            preds = (torch.sigmoid(logits) > 0.5).float()
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
    
    val_acc = val_correct / val_total
    train_acc = train_correct / train_total
    
    print(f"\nEpoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")
    
    # Learning rate scheduling
    scheduler.step(val_acc)
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Current learning rate: {current_lr:.6f}")
    
    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), "best_qrnn_sst2.pt")
        print(f"✓ New best model saved! Val Acc: {val_acc:.4f}")
    else:
        patience_counter += 1
        print(f"No improvement. Patience: {patience_counter}/{max_patience}")
        
    # Early stopping
    if patience_counter >= max_patience:
        print(f"\nEarly stopping triggered after {epoch+1} epochs")
        break

print(f"\n{'='*50}")
print(f"Training Complete!")
print(f"Best Validation Accuracy: {best_acc:.4f}")
print(f"{'='*50}")
