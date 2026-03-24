"""
Quantum encoding functions for the hybrid autoencoder.

These functions apply quantum encoding gates INSIDE a PennyLane QNode.
They are called from within circuit definitions and apply gates as side effects.
"""

import math
import pennylane as qml
import torch


def angle_encode(inputs, n_qubits):
    """Apply angle encoding to qubits.
    
    Encodes classical data as rotation angles on qubits using RY gates.
    Each classical value maps to a single qubit rotation.
    
    Input size requirement:
        - inputs must be a 1D tensor of length exactly n_qubits
        - values should be in range [-1, 1] for full rotation range
        - Each input[i] is encoded as RY(input[i] * pi) on qubit i
    
    Args:
        inputs: 1D tensor of length n_qubits with values in [-1, 1].
        n_qubits: Number of qubits to encode onto.
        
    Note:
        This function applies gates as side effects within a QNode context.
        It does not return anything.
    """
    for i in range(n_qubits):
        qml.RY(inputs[i] * math.pi, wires=i)


def amplitude_encode(inputs, n_qubits):
    """Apply amplitude encoding to qubits.
    
    Encodes classical data as quantum amplitudes using AmplitudeEmbedding.
    This is a more compact encoding that can represent 2^n_qubits classical
    values on n_qubits qubits.
    
    Input size requirement:
        - inputs must be a 1D tensor of length exactly 2**n_qubits
        - For 1 qubit: needs 2 features
        - For 6 qubits: needs 64 features
        - normalize=True handles inputs that don't sum to 1
    
    Args:
        inputs: 1D tensor of length 2**n_qubits.
        n_qubits: Number of qubits to encode onto.
        
    Note:
        This function applies gates as side effects within a QNode context.
        It does not return anything.
    """
    qml.AmplitudeEmbedding(
        inputs, 
        wires=range(n_qubits), 
        normalize=True
    )
