import numpy as np
import pandas as pd
import preprocess as pp
import time

def change_lable(df_des:pd.DataFrame, de_src:pd.DataFrame):
    if df_des.shape != de_src.shape:
        raise ValueError("DataFrames must have the same shape")
    
    df_des.index = de_src.index
    df_des.columns = de_src.columns
    return df_des, de_src


if __name__ == "__main__":
    data = ['goolam', 'Muraro', 'Pollen','Quake_Smart-seq2_Diaphragm', 'Yan']
    # # data = ['Romanov', 'Wang']
    # #load data
    # path_source = 'E:/Quoc/NCKH/Data/csv_data'
    # path_origin  = 'E:/Quoc/code/process_data/pre_data'
    
    # for name in data:
    #     do_time = time.time()
    #     print('************************')
    #     file_origin = f'{path_origin}/{name}_processed.csv'
    #     file_source = f'{path_source}/{name}.csv'
    #     print(f'expressing data: {name}')
    #     print(f'loading data {name}.csv ...')
    #     df_origin = pd.read_csv(file_origin, index_col=0, header=0)
    #     print(f'file {name}.csv loaded take {time.time() - do_time:.2f} seconds!')
    #     do_time = time.time()
    #     print(f'loading data {name}_processed.csv ...')
    #     df_source = pd.read_csv(file_source, index_col=0, header=0)
    #     print(f'file {name}_processed.csv loaded! take {time.time() - do_time:.2f} seconds!')
    #     do_time = time.time()
    #     print('Filtering data ...')
    #     x_source_filtered, genes_mask = pp.filter_data(df_source.values)
    #     print('Data filtered! take {:.2f} seconds!'.format(time.time() - do_time))
    #     dp_time = time.time()
    #     print('Changing labels ...')
    #     df_source_filtered = pd.DataFrame(x_source_filtered)
    #     df_source_filtered.index = df_source.index
    #     df_source_filtered.columns = df_source.columns[genes_mask]
    #     print(df_origin.T.shape)
    #     print(df_source_filtered.shape)
    #     df_changed, _ = change_lable(df_origin.T, df_source_filtered)
    #     print('Labels changed! take {:.2f} seconds!'.format(time.time() - dp_time))
    #     output_file = f'E:/Quoc/code/process_data/procesed_data/{name}_imputed.csv'
    #     df_changed.to_csv(output_file)
    #     print(f'Processed data saved to {output_file} take {time.time() - do_time:.2f} seconds!')
        
    # do_time = time.time()     
    # print('************************')
    # name = 'GSE75748_sc_time_course_ec_transpose_filtered.csv'
    # file_origin = f'E:/Quoc/NCKH/Imputation/ACImpute/AcImpute/data_impute/GSE75748_sc_time_course_ec_transpose_filtered_AcImpute.csv'
    # file_source = f'E:/Quoc/NCKH/Imputation/ACImpute/AcImpute/test_data/GSE75748_sc_time_course_ec_transpose_filtered.csv'
    # print(f'expressing data: {name}')
    # print(f'loading data {name}.csv ...')
    # df_origin = pd.read_csv(file_origin, index_col=0, header=0)
    # print(f'file {name}.csv loaded take {time.time() - do_time:.2f} seconds!')
    # do_time = time.time()
    # print(f'loading data {name}_processed.csv ...')
    # df_source = pd.read_csv(file_source, index_col=0, header=0)
    # print(f'file {name}_processed.csv loaded! take {time.time() - do_time:.2f} seconds!')
    # do_time = time.time()
    # print('Filtering data ...')
    # x_source_filtered, genes_mask = pp.filter_data(df_source.values)
    # print('Data filtered! take {:.2f} seconds!'.format(time.time() - do_time))
    # dp_time = time.time()
    # print('Changing labels ...')
    # df_source_filtered = pd.DataFrame(x_source_filtered)
    # df_source_filtered.index = df_source.index
    # df_source_filtered.columns = df_source.columns[genes_mask]
    # print(df_origin.shape)
    # print(df_source_filtered.shape)
    # df_changed, _ = change_lable(df_origin.T, df_source_filtered)
    # print('Labels changed! take {:.2f} seconds!'.format(time.time() - dp_time))
    # output_file = f'E:/Quoc/code/process_data/procesed_data/{name}_imputed.csv'
    # df_changed.to_csv(output_file)
    # print(f'Processed data saved to {output_file} take {time.time() - do_time:.2f} seconds!')
    
    for d in data:
        pass
    