import pandas as pd

x = pd.read_csv('./demo_data/GSE75748_sc_cell_type_ec_.csv',
                header=0,
                index_col=0)   # <--- đúng

# x.T.to_csv('./demo_data/GSE75748_sc_H1_DEC.csv')


print(x.shape)