import torch

# Kiểm tra xem CUDA có khả dụng không
print("CUDA available:", torch.cuda.is_available())

# Số GPU có thể sử dụng
print("Number of GPUs:", torch.cuda.device_count())

# Tên GPU (nếu có)
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

# Kiểm tra thiết bị mặc định
print("Current device:", torch.cuda.current_device())

