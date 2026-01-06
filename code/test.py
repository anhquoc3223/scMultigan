# số cell và số cluster
num_cells = 1018
K = 10

# tạo label block
labels = []
base_count = num_cells // K
remainder = num_cells % K

for i in range(K):
    count = base_count + (1 if i < remainder else 0)
    labels.extend([i] * count)

# lưu file txt
with open('label_563_block.txt', 'w') as f:
    for label in labels:
        f.write(f"{label}\n")

print("File label_563_block.txt đã được tạo, 563 dòng theo block cluster.")
