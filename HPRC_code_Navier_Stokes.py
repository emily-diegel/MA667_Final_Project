# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 15:49:23 2026

@author: 17818
"""

# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt 
import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

#======================================================================

# Load data

train_path = '/scratch/user/emilydiegel/nsforcing_train_128.pt'
test_path = '/scratch/user/emilydiegel/nsforcing_test_128.pt'

train_data = torch.load(train_path)
test_data = torch.load(test_path)

#======================================================================

# Format data

def generate_navier_data(n_samples_train = 10000, n_samples_test = 2000, N=128):

  X_train = np.zeros((n_samples_train, N, N, 3))
  Y_train = np.zeros((n_samples_train, N, N, 1))
  X_test = np.zeros((n_samples_test, N, N, 3))
  Y_test = np.zeros((n_samples_test, N, N, 1))

  x = np.linspace(0,1,N)
  y = np.linspace(0,1,N)

  X_grid, Y_grid = np.meshgrid(x, y, indexing = 'xy')

  # Format data (f(x,y), x, y) (w(x,y))

  for i in range(n_samples_train):
    X_train[i, :, :, 0] = train_data['x'][i]
    X_train[i, :, :, 1] = X_grid
    X_train[i, :, :, 2] = Y_grid
    Y_train[i, :, :, 0] = train_data['y'][i]

  for i in range(n_samples_test):
    X_test[i, :, :, 0] = test_data['x'][i]
    X_test[i, :, :, 1] = X_grid
    X_test[i, :, :, 2] = Y_grid
    Y_test[i, :, :, 0] = test_data['y'][i]

  return X_train,Y_train, X_test, Y_test

def normalize_data(X_train,Y_train, X_test, Y_test, eps):
    x_mean = X_train[..., 0].mean()
    x_std  = X_train[..., 0].std()

    X_train_norm = X_train.copy()
    X_test_norm  = X_test.copy()
    
    X_train_norm[..., 0] = (X_train[..., 0] - x_mean) / (x_std + eps)
    X_test_norm[..., 0]  = (X_test[..., 0]  - x_mean) / (x_std + eps)
    
    y_mean = Y_train[...,0].mean()
    y_std = Y_train[...,0].std()
    
    Y_train_norm = Y_train.copy()
    Y_test_norm  = Y_test.copy()
    
    Y_train_norm[..., 0] = (Y_train[..., 0] - y_mean) / (y_std + eps)
    Y_test_norm[..., 0]  = (Y_test[..., 0]  - y_mean) / (y_std + eps)
    
    np.savez("navier_norm_stats.npz",
         x_mean=x_mean,
         x_std=x_std,
         y_mean=y_mean,
         y_std=y_std)
    
    return X_train_norm,Y_train_norm, X_test_norm, Y_test_norm

#=====================================================================

# Architecture of Fourier Neural Operator 

class Fourier_Block2D(nn.Module):

  def __init__(self, in_channels, out_channels, modes_x, modes_y):
    super(Fourier_Block2D, self).__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.modes_x = modes_x # Fourier modes in the x direction
    self.modes_y = modes_y # Fourier modes in the y direction

    self.scale = 1 / (in_channels * out_channels)
    # Inititalize weights with scaling

    # Low positive k values
    self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes_x, self.modes_y, dtype=torch.cfloat))
    # Negative k values
    self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes_x, self.modes_y, dtype=torch.cfloat))

  def mult(self, input, weights):
    return torch.einsum("bixy,ioxy->boxy", input, weights)

  def forward(self, x):
    # [Batch, C_in, Nx, Ny] -> [Batch, C_in, Nx, Ny//2 + 1] Only nonnegative frequncies in ky
    x_hat = torch.fft.rfft2(x)

    # [Batch, C_out, Nx, Ny//2 + 1]
    fourier_tensor = torch.zeros(x.shape[0], self.out_channels, x.size(-2), x.size(-1)//2 + 1, device=x.device, dtype=torch.cfloat)

    # [Batch, C_in, self.modes_x, self.modes_y] * [C_in, C_out, self.modes_x, self.modes_y] -> [Batch, C_out, self.modes_x, self.modes_y]
    fourier_tensor[:,:,:self.modes_x, :self.modes_y] = self.mult(x_hat[:,:,:self.modes_x, :self.modes_y], self.weights1)
    fourier_tensor[:,:,-self.modes_x:, :self.modes_y] = self.mult(x_hat[:,:,-self.modes_x:, :self.modes_y], self.weights2)
    x = torch.fft.irfft2(fourier_tensor, s=(x.size(-2), x.size(-1)))
    return x

#=======================================================================

# Create Fourier Nueral Operator model

class FNO2D(nn.Module):
  def __init__(self, modes_x, modes_y, width):
    super(FNO2D, self).__init__()

    self.modes_x = modes_x
    self.modes_y = modes_y
    self.width = width

    self.lifting = nn.Linear(3, self.width) # input channel is 3: (f(x,y), x, y)

    self.fourier1 = Fourier_Block2D(self.width, self.width, modes_x, modes_y)
    self.fourier2 = Fourier_Block2D(self.width, self.width, modes_x, modes_y)
    self.fourier3 = Fourier_Block2D(self.width, self.width, modes_x, modes_y)
    self.fourier4 = Fourier_Block2D(self.width, self.width, modes_x, modes_y)

    self.w1 = nn.Conv2d(self.width, self.width, 1)
    self.w2 = nn.Conv2d(self.width, self.width, 1)
    self.w3 = nn.Conv2d(self.width, self.width, 1)
    self.w4 = nn.Conv2d(self.width, self.width, 1)

    self.projection1 = nn.Linear(self.width, 128)
    self.projection2 = nn.Linear(128, 1)

  def forward(self, x):
    x = self.lifting(x) # [Batch, Nx, Ny, C] -> [Batch, Nx, Ny, Width]
    x = x.permute(0, 3, 1, 2) # [Batch, Width, Nx, Ny]

    x1 = self.fourier1(x)
    x2 = self.w1(x)
    x = x1 + x2
    x = F.relu(x) #think about gelu

    x1 = self.fourier2(x)
    x2 = self.w2(x)
    x = x1 + x2
    x = F.relu(x)

    x1 = self.fourier3(x)
    x2 = self.w3(x)
    x = x1 + x2
    x = F.relu(x)

    x1 = self.fourier4(x)
    x2 = self.w4(x)
    x = x1 + x2

    x = x.permute(0, 2, 3, 1) # [Batch, Nx, Ny, Width]
    x = self.projection1(x) # [Batch, Nx, Ny, 128]
    x = F.relu(x)
    x = self.projection2(x) # [Batch, Nx, Ny, 1]
    return x

#========================================================================

# Prepare and generate data

X_train, Y_train, X_test, Y_test = generate_navier_data()
X_trainN,Y_trainN, X_testN, Y_testN = normalize_data(X_train,Y_train, X_test, Y_test, 0.000001)

X_train_tensor = torch.tensor(X_trainN, dtype=torch.float32)
Y_train_tensor = torch.tensor(Y_trainN, dtype=torch.float32)
X_test_tensor = torch.tensor(X_testN, dtype=torch.float32)
Y_test_tensor = torch.tensor(Y_testN, dtype=torch.float32)

train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(test_dataset, batch_size=32)

#========================================================================

# Intialize model

model = FNO2D(modes_x=20, modes_y=20, width=64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss = nn.MSELoss()

#========================================================================

# Train model 

loss_history_train = []
loss_history_val = []

epochs = 300
for epoch in range(epochs):
  model.train()
  
  train_loss_epoch = 0.0
  num_batches = 0
  
  for x, y in train_loader:
      
    x = x.to(device)  
    y = y.to(device)
    
    optimizer.zero_grad()
    output = model(x)
    train_loss = loss(output, y)
    train_loss.backward()
    optimizer.step()
    
    train_loss_epoch += train_loss.item()
    num_batches += 1

  train_loss_epoch /= num_batches
  loss_history_train.append(train_loss_epoch)

  model.eval()
  
  val_loss_epoch = 0.0
  num_batches = 0
  
  with torch.no_grad():
    for x, y in val_loader:
        
      x = x.to(device)
      y = y.to(device)
      
      output = model(x)
      val_loss = loss(output, y)
      
      val_loss_epoch += val_loss.item()
      num_batches += 1
      
    val_loss_epoch /= num_batches
    loss_history_val.append(val_loss_epoch)
        

  if epoch % (epochs // 100) == 0:
        print(f'[Training] Epoch: {epoch}, loss_train: {loss_history_train[-1]:.2e}, loss_test: {loss_history_val[-1]:.2e}')
  if (epoch + 1) % 25 == 0:
        torch.save(model.state_dict(), f"model_epoch_{epoch+1}.pth")

# Convert lists to numpy arrays

epochs_array = np.arange(1, len(loss_history_train) + 1)
train_array = np.array(loss_history_train)
test_array  = np.array(loss_history_val)

np.savez(
    "fno_loss_curves.npz",
    epochs=epochs_array,
    train_loss=train_array,
    test_loss=test_array
)

print("Saved loss curves to fno_loss_curves.npz")    

print('[Training] Finished.')

torch.save(model.state_dict(), "model.pth")

# Plot results 

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(np.arange(len(loss_history_train)), loss_history_train, label='train', color='blue')
plt.xlabel('Epoch')
plt.ylabel('Training Loss')
plt.yscale('log')
plt.title('Training Loss')

plt.subplot(1, 2, 2)
plt.plot(np.arange(len(loss_history_val)), loss_history_val, label='test', color='red')
plt.xlabel('Epoch')
plt.ylabel('Test Loss')
plt.yscale('log')
plt.title('Test Loss')
plt.savefig('Training_Testing_Loss.png')
