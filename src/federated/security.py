"""

Originally we made this file to implement the security features of our federated learning system.
It includes functions for Shamir's Secret Sharing, CKKS encryption, quantum-resistant hashing, AES encryption/decryption
and simulating QKD resources.
We concluded that security features are not necessary for our current implementation, so we branched out this version of the model.

"""

import random
import struct
from hashlib import sha256
import numpy as np
import tenseal as ts
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import padding
import os

# Prime number for Shamir's Secret Sharing
PRIME = 104729

# Shamir's Secret Sharing: Splitting weights
def shamir_split(secret, n, k, prime=PRIME):
    coeffs = [secret] + [random.randint(0, prime - 1) for _ in range(k - 1)]
    shares = [(i, sum(c * (i ** j) for j, c in enumerate(coeffs)) % prime) for i in range(1, n + 1)]
    return shares

# Encrypt weights with CKKS
def encrypt_weights(weights, context):
    encrypted_weights = []
    for weight in weights:
        flat_weights = weight.flatten().tolist()
        encrypted_vector = ts.ckks_vector(context, flat_weights)
        encrypted_weights.append(encrypted_vector)
    return encrypted_weights

# Generate a quantum-resistant hash (SHA-256)
def qhash(data):
    return sha256(data.encode()).hexdigest()

# Convert the aggregated Qhash to bytes32 for Blockchain
def str_to_bytes32(input_str):
    return bytes.fromhex(input_str)

# Encrypt the plaintext weights using AES key
def encrypt_with_aes(plaintext_weights, key):
    if len(key) not in {16, 24, 32}:
        raise ValueError("Invalid AES key length. Must be 16, 24, or 32 bytes.")

    cipher = Cipher(algorithms.AES(key), modes.ECB(), backend=default_backend())
    encryptor = cipher.encryptor()

    plaintext_bytes = b"".join(plaintext_weights)
    padder = padding.PKCS7(128).padder()
    padded_data = padder.update(plaintext_bytes) + padder.finalize()

    encrypted_weights = []
    for i in range(0, len(padded_data), 16):
        block = padded_data[i:i + 16]
        encrypted_weights.append(encryptor.update(block))

    return encrypted_weights

# Decrypt the encrypted global model using the AES key
def decrypt_with_aes(encrypted_model, key):
    if len(key) not in {16, 24, 32}:
        raise ValueError("Invalid AES key length. Must be 16, 24, or 32 bytes.")

    cipher = Cipher(algorithms.AES(key), modes.ECB(), backend=default_backend())
    decryptor = cipher.decryptor()

    decrypted_bytes = b"".join([decryptor.update(block) for block in encrypted_model])
    unpadder = padding.PKCS7(128).unpadder()
    plaintext_bytes = unpadder.update(decrypted_bytes) + unpadder.finalize()

    decrypted_weights = [struct.unpack("!f", plaintext_bytes[i:i + 4])[0] for i in range(0, len(plaintext_bytes), 4)]
    return decrypted_weights

# Simulate QKD key generation for secure model redistribution
def simulate_qkd_resources(num_nodes):
    return {node_id: {"key": os.urandom(16)} for node_id in range(num_nodes)}