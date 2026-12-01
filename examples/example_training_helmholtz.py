#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from spectra.learning.helmholtz import train_deeponet_helmholtz, train_noisenet

# -------------------------
# Run training
# -------------------------
for k in [2 * np.pi]:
    
    # 1. Train the Main DeepONet
    print("Starting DeepONet training...")
    train_deeponet_helmholtz(k=k, epochs=300)
    
    # # 2. Train the NoiseNet 
    # print("\nStarting NoiseNet training...")
    # train_noisenet(k=k, epochs=300)