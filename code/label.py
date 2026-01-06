import pandas as pd
import preprocess as pp

# # Đọc file CSV
# df = pd.read_csv("data.csv")

# # Lấy cột đầu làm label
# labels = df.iloc[:, 0]

# # Xuất ra file txt (mỗi label một dòng)
# labels.to_csv("label.txt", index=False, header=False)

path = './data/raw_data'
data = ['Baron_filtered', 'goolam_filtered', 'Melanoma_5K_filtered', 'mouse_ES_cell_filtered', 'Muraro_filtered', 'Pollen_filtered', 
        'Quake_Smart-seq2_Diaphragm_filtered', 'Quake_Smart-seq2_Lung_filtered', 'Quake_Smart-seq2_Trachea_filtered',
        'Romanov_filtered', 'Wang_filtered']

for d in data:
    print('********************************************')
    file = f'{d}.csv'
    df = pd.read_csv(f'{path}/{file}', index_col=0, header=0)
    print(df.shape)
    df_filtered = pp.normalize_and_log_single(df.values, do_normalize=True, do_log=True)
    print(df_filtered.shape)
    pd.DataFrame(df_filtered).T.to_csv(f'./data/normalize/{d}_norm.csv')
    print('********************************************')

# for d in data: 
#     # Đọc file CSV
#     print('********************************************')
#     file = f'{d}.csv'
#     df = pd.read_csv(f'{path}/{file}')

#     # Lấy cột đầu làm label
#     labels = df.iloc[:, 0]

#     # Xuất ra file txt (mỗi label một dòng)
#     labels.to_csv(f"{file}_label.txt", index=False, header=False)
#     print('********************************************')