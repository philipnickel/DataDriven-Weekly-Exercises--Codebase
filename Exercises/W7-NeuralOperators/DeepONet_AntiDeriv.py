import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import platform

import time
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import torch.nn.init as init



# Set the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Check for ARM architecture
architecture = platform.machine()
if 'arm' in architecture or 'aarch' in architecture:
    print("Architecture: ARM")
else:
    print(f"Architecture: {architecture}")

# Optional: More detailed GPU check
if device == "cuda":
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs available: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

# Check for CPU information
cpu_info = platform.processor()
if cpu_info:
    print(f"CPU: {cpu_info}")
else:
    print("CPU information not available.")


# Set default tensor type in PyTorch to float64 precision
torch.set_default_dtype(torch.float32)

# for reproducibility, define a seed manually
seed = 28 # 21 # 13
torch.manual_seed(seed)
np.random.seed(seed)

# Data size constants
_SENSORS = 100
_NUM_POINTS = 100
_POINT_DIM = 1
_TRAIN_SIZE = 150
_TEST_SIZE = 1000

# Network size
BRANCH_HIDDEN = 40
BRANCH_OUT = 40
TRUNK_HIDDEN = 40
TRUNK_OUT = 40



def to_tensor(arr):
    return torch.tensor(arr, dtype=torch.float32, device=device)

def to_numpy(arr):
    return arr.detach().cpu().numpy()

# Load data set
data_train = np.load("DATA/DeepXDE/antiderivative_aligned_train.npz", allow_pickle=True)
data_test = np.load("DATA/DeepXDE/antiderivative_aligned_test.npz", allow_pickle=True)
X_train, y_train = (to_tensor(data_train["X"][0]), to_tensor(data_train["X"][1])), to_tensor(data_train["y"])
X_test, y_test = (to_tensor(data_test["X"][0]), to_tensor(data_test["X"][1])), to_tensor(data_test["y"])

print("Training data shapes:")
print("Branch input:  ", X_train[0].shape)
print("Trunk input:   ", X_train[1].shape)
print("Output:        ", y_train.shape)

print("\nTest data shapes:")
print("Branch input:  ", X_test[0].shape)
print("Trunk input:   ", X_test[1].shape)
print("Output:        ", y_test.shape)



import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.distance import cdist

def generate_grf_antiderivative_data(num_samples=150, num_points=100, length_scale=0.2, seed=None):
    """
    Generate (v(x), u(x)) pairs by sampling v from a Gaussian random field (GRF)
    and computing u(x) = ∫ v(x) dx with u(0) = 0.
    
    Args:
        num_samples (int): Number of samples to generate.
        num_points (int): Number of spatial grid points (resolution of v(x), u(x)).
        length_scale (float): Length scale parameter for the GRF kernel.
        seed (int or None): Seed for reproducibility.
        
    Returns:
        x_grid: 1D numpy array of grid points in [0, 1].
        v_data: (num_samples, num_points) array of v(x) samples.
        u_data: (num_samples, num_points) array of corresponding u(x).
    """
    if seed is not None:
        np.random.seed(seed)

    # Uniform grid over [0, 1]
    x_grid = np.linspace(0, 1, num_points)
    
    # Create the squared exponential kernel (RBF kernel)
    dists = cdist(x_grid[:, None], x_grid[:, None], 'euclidean')
    kernel = np.exp(-0.5 * (dists / length_scale) ** 2)

    # Sample v(x) from multivariate normal with this kernel as covariance
    v_data = np.random.multivariate_normal(mean=np.zeros(num_points), cov=kernel, size=num_samples)

    # Compute u(x) = integral of v(x) using cumulative trapezoidal rule
    u_data = np.array([cumulative_trapezoid(v, x_grid, initial=0.0) for v in v_data])

    return x_grid, v_data, u_data


# Generate data
x, v_samples, u_samples = generate_grf_antiderivative_data(num_samples=150, seed=42)



class BranchNet(nn.Module):
    # Network used to learn from input function

    def __init__(self, num_features, num_hidden, num_output):
        super(BranchNet, self).__init__()

        # Parameters of each layer
        self.W_1 = Parameter(init.xavier_normal_(torch.Tensor(num_hidden[0], num_features)))
        self.b_1 = Parameter(init.constant_(torch.Tensor(num_hidden[0]), 0))

        self.W_2 = Parameter(init.xavier_normal_(torch.Tensor(num_hidden[1], num_hidden[0])))
        self.b_2 = Parameter(init.constant_(torch.Tensor(num_hidden[1]), 0))

        self.W_3 = Parameter(init.xavier_normal_(torch.Tensor(num_output, num_hidden[1])))
        self.b_3 = Parameter(init.constant_(torch.Tensor(num_output), 0))

        self.activation = torch.nn.Tanh()

    def forward(self, x):
        x = F.linear(x, self.W_1, self.b_1)
        x = self.activation(x)
        x = F.linear(x, self.W_2, self.b_2)
        x = self.activation(x)
        x = F.linear(x, self.W_3, self.b_3)
        return x


class TrunkNet(nn.Module):
    # Network used to process coordinates

    def __init__(self, num_features, num_hidden, num_output):
        super(TrunkNet, self).__init__()

        # Parameters of each layer

        self.W_1 = Parameter(init.xavier_normal_(torch.Tensor(num_hidden[0], num_features)))
        self.b_1 = Parameter(init.constant_(torch.Tensor(num_hidden[0]), 0))

        self.W_2 = Parameter(init.xavier_normal_(torch.Tensor(num_hidden[1], num_hidden[0])))
        self.b_2 = Parameter(init.constant_(torch.Tensor(num_hidden[1]), 0))

        self.W_3 = Parameter(init.xavier_normal_(torch.Tensor(num_output, num_hidden[1])))
        self.b_3 = Parameter(init.constant_(torch.Tensor(num_output), 0))

        self.activation = torch.nn.Tanh()

    def forward(self, x):
        x = F.linear(x, self.W_1, self.b_1)
        x = self.activation(x)
        x = F.linear(x, self.W_2, self.b_2)
        x = self.activation(x)
        x = F.linear(x, self.W_3, self.b_3)
        x = self.activation(x) # Post-activation
        return x


# Define the two networks
branch = BranchNet(_SENSORS, [BRANCH_HIDDEN, BRANCH_HIDDEN], BRANCH_OUT).to(device)
trunk = TrunkNet(_POINT_DIM, [TRUNK_HIDDEN,  TRUNK_HIDDEN],  TRUNK_OUT ).to(device)

# The DeepONet output is a dot product of the branch and trunk outputs
def DeepONet(v, x):
    # Dot product of branch and trunk outputs
    return torch.sum(branch(v)*trunk(x), dim=-1)

# Define the loss function
mse = torch.nn.MSELoss()
params = list(branch.parameters()) + list(trunk.parameters())


EPOCHS = [1000, 1000]
LEARNING_RATES = [1e-3, 5e-4]
losses = []

print_every = 100
batch_size = 1000
unique_train_samples = _TRAIN_SIZE*_NUM_POINTS

num_batches = unique_train_samples // batch_size

branch.train()
trunk.train()

for LR, num_epochs in zip(LEARNING_RATES, EPOCHS):

    optimizer = torch.optim.Adam(params, lr=LR)
    print("\nUsing learning rate: ", LR)
    time_start = time.perf_counter()

    for epoch in range(num_epochs):

        losssave = 0
        idx = torch.randperm(unique_train_samples)

        for i in range(num_batches):

            # Calculate indices
            ii = idx[i*batch_size:(i+1)*batch_size]
            branch_idx = ii // _NUM_POINTS
            trunk_idx = ii % _NUM_POINTS

            # Get data from indices
            v_batch = X_train[0][branch_idx]
            x_batch = X_train[1][trunk_idx]
            u_batch = y_train.ravel()[ii]

            # DeepONet prediction
            d_batch = DeepONet(v_batch, x_batch)

            # Calculate loss
            loss = mse(u_batch, d_batch)

            # Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losssave += loss

        losses.append(float(losssave / num_batches))


        if (epoch+1) % print_every == 0:
            print("Epoch %4i:   Train Loss = %2.2e" % (
					epoch+1, losses[-1]))
    print("Time:", time.perf_counter()-time_start, "seconds")

    # Evaulate model
branch.eval()
trunk.eval()
predictions = np.array([to_numpy(DeepONet(X_test[0][i], X_test[1])) for i in range(_TEST_SIZE)])
print("Test MSE: %2.2e" % np.mean(np.square(predictions-to_numpy(y_test))))

# Choose random test index for plotting
IDX = 100

y_pred = DeepONet(X_test[0][IDX], X_test[1])
plt.plot(to_numpy(X_test[1]), to_numpy(X_test[0][IDX]))
plt.plot(to_numpy(X_test[1]), to_numpy(y_pred))
plt.plot(to_numpy(X_test[1]), to_numpy(y_test[IDX]), linestyle="--")
plt.legend(["Input function", "Antiderivative (prediction)", "Antiderivative (true function)"])
plt.xlabel('y')
plt.ylabel('G(u)(y)')
plt.show()


