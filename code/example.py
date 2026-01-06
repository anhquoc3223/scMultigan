import pandas as pd

# Đọc dữ liệu
file1 = pd.read_csv('./imputed_data/scMultiGAN_sc_cell_fixed.csv')
file2 = pd.read_csv('./imputed_data/scMultiGAN_sc_h1_fixed.csv')
# file2 = file2[:,1:1016]
print(file1.shape)
print(file2.shape)

# Lưu lại file
file1.T.to_csv('./imputed_data/GSE75748_sc_cell_type_ec_transpose_imputed.csv')
file2.T.to_csv('./imputed_data/GSE75748_sc_H1_DEC_transpose_imputed.csv')

'''
python ./code/train_scMultiGAN_impute.py --epoch 100 --batch-size 12 --save-interval 10 --d_file "./demo_data/GSE75748_sc_cell_type_ec__norm.csv" --c_file  "./demo_data/GSE75748_sc_H1_DEC_transpose.txt" --img_size 139 --ncls 10 --lr 1e-4 --pretrain "./model/0099.pth" --output_dir "./" --imputeronly
'''
