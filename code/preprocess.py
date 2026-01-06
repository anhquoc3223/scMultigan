import time
import pandas as pd
import numpy as np
import scanpy as sc
import anndata as ad
from scipy import sparse as sp
import os

def load_real_data(file_path, min_cells=1, round_input=False):
    
    # --- Load file ---
    df = pd.read_csv(file_path, index_col=0)
    X_raw = df.values
    print(f"[INFO] Loaded data: {X_raw.shape[0]} × {X_raw.shape[1]} (before filtering)")

    # --- Detect orientation ---
    # We expect rows=cells, columns=genes. If not, transpose automatically.
    if X_raw.shape[0] < X_raw.shape[1]:
        print("[INFO] Detected genes as columns → assuming cells × genes format.")
        X = X_raw
    else:
        print("[INFO] Detected genes as rows → transposing to cells × genes.")
        X = X_raw.T
        df_temp = pd.DataFrame(X)
        df_temp.index=df.columns
        df_temp.columns=df.index
        df=df_temp

    # --- Optional rounding ---
    if round_input:
        print("[INFO] Rounding input to nearest integer (for raw counts).")
        X = np.round(X).clip(min=0)

    # --- Filter out genes not expressed in any cell ---
    adata = sc.AnnData(X)
    gene_counts = np.sum(adata.X > 0, axis=0)
    genes_to_keep = gene_counts >= min_cells
    X_filtered = X[:, genes_to_keep].astype(np.float32)
    df_filtered = df.loc[:, genes_to_keep]
    
    print(f"[INFO] Filtered genes: {np.sum(genes_to_keep)} kept out of {len(genes_to_keep)}")

    print(df_filtered.columns)
    print(df_filtered.index)

    return X_filtered, df_filtered


def load_and_filter_data(dropout_rate):
    """Load and filter data for a specific dropout rate"""
    # Load the counts data
    counts_file = f"sim.Tung/sim.Tung.drop{dropout_rate}/SplatDrop_counts.csv"
    df3 = pd.read_csv(counts_file)
    Xmiss_original = df3.iloc[:, 1:].values.T

    # Load true counts
    truecounts_file = f"sim.Tung/sim.Tung.drop{dropout_rate}/SplatDrop_TrueCounts.csv"
    df1 = pd.read_csv(truecounts_file)
    X_original = df1.iloc[:, 1:].values.T
    
    # Apply gene filtering
    adata = sc.AnnData(Xmiss_original)
    gene_counts = np.sum(adata.X > 0, axis=0)
    genes_to_keep_mask = gene_counts >= 10
    
    # Filter all matrices consistently
    Xmiss = Xmiss_original[:, genes_to_keep_mask].astype('float32')
    X = X_original[:, genes_to_keep_mask]

    return X, Xmiss

def load_and_filter_data_n(dropout_rate):
    """Load and filter data for a specific dropout rate"""
    # Load the counts data
    counts_file = f"sim.Tung/sim.Tung.drop{dropout_rate}/SplatDrop_counts.csv"
    df3 = pd.read_csv(counts_file)
    Xmiss_original = df3.iloc[:, 1:].values.T

    # Load true counts
    truecounts_file = f"sim.Tung/sim.Tung.drop{dropout_rate}/SplatDrop_TrueCounts.csv"
    df1 = pd.read_csv(truecounts_file)
    X_original = df1.iloc[:, 1:].values.T
    
    # Load mask
    mask_file = f"sim.Tung/sim.Tung.drop{dropout_rate}/SplatDrop_Dropout.csv"
    df2 = pd.read_csv(mask_file)
    Xmask_original = df2.iloc[:, 1:].values.T
    
    # Apply gene filtering
    adata = sc.AnnData(Xmiss_original)
    gene_counts = np.sum(adata.X > 0, axis=0)
    genes_to_keep_mask = gene_counts >= 10
    
    # Filter all matrices consistently
    Xmiss = Xmiss_original[:, genes_to_keep_mask].astype('float32')
    X = X_original[:, genes_to_keep_mask]
    Xmask = Xmask_original[:, genes_to_keep_mask]

    return X, Xmiss, Xmask

def normalize_and_log_single(X, do_normalize=True, do_log=True, target_sum=1e4, copy=True):
    """
    Chuẩn hoá và log-transform cho 1 ma trận biểu hiện X (cells × genes).

    - do_normalize: có chuẩn hoá tổng mỗi cell về target_sum không.
    - do_log: có áp dụng log1p không.
    - target_sum: giá trị chuẩn hoá tổng mỗi cell (mặc định 1e4).
    - copy: True → không thay đổi X gốc.
    Trả về:
        X_processed (numpy.ndarray hoặc scipy.sparse)
    """

    adata = ad.AnnData(X.copy() if copy else X)

    if do_normalize:
        sc.pp.normalize_total(adata, target_sum=target_sum, exclude_highly_expressed=False)

    if do_log:
        sc.pp.log1p(adata)

    X_processed = adata.X
    # Ép kiểu an toàn
    X_processed = X_processed.astype(np.float32) if sp.issparse(X_processed) else np.asarray(X_processed, dtype=np.float32)

    return X_processed

def normalize_and_log(X, X_imp, do_normalize=True, do_log=True, target_sum=1e4, copy=True):
    """
    Chuẩn hóa X bằng scanpy và áp dụng CHÍNH XÁC cùng phép biến đổi lên X_imp.
    - target_sum: giống sc.pp.normalize_total (mặc định 1e4).
    - Yêu cầu X và X_imp có cùng số hàng (cell).
    """

    # Tổng theo cell trên X (trước chuẩn hóa)
    if sp.issparse(X):
        total_counts_X = np.asarray(X.sum(axis=1)).ravel()
    else:
        total_counts_X = X.sum(axis=1).ravel()

    # Tránh chia 0
    safe_total = total_counts_X.copy()
    safe_total[safe_total == 0] = 1.0


    adata = ad.AnnData(X.copy() if copy else X)
    if do_normalize:
        sc.pp.normalize_total(adata, target_sum=target_sum, exclude_highly_expressed=False)
    if do_log:
        sc.pp.log1p(adata)
    X_norm = adata.X

    #    factor_i = total_counts_X[i] / target_sum  -> X_imp / factor_i
    if do_normalize:
        factors = safe_total / float(target_sum)
        if sp.issparse(X_imp):
            X_imp_scaled = X_imp.multiply(1.0 / factors[:, None])
        else:
            X_imp_scaled = X_imp / factors[:, None]
    else:
        X_imp_scaled = X_imp.copy()

    # 3) Log1p nếu cần
    if do_log:
        if sp.issparse(X_imp_scaled):
            coo = X_imp_scaled.tocoo()
            coo.data = np.log1p(coo.data)
            X_imp_scaled = coo.tocsr()
        else:
            X_imp_scaled = np.log1p(X_imp_scaled)

    X_norm = X_norm.astype(np.float32) if sp.issparse(X_norm) else np.asarray(X_norm, dtype=np.float32)
    X_imp_scaled = X_imp_scaled.astype(np.float32) if sp.issparse(X_imp_scaled) else np.asarray(X_imp_scaled, dtype=np.float32)

    return X_norm, X_imp_scaled



def filter_data(X):
    # Apply gene filtering
    adata = sc.AnnData(X)
    gene_counts = np.sum(adata.X > 0, axis=0)
    genes_to_keep_mask = gene_counts >= 10
     
    X = X[:, genes_to_keep_mask]
  
    return X

def filter_data_mask(X):
    # Apply gene filtering
    adata = sc.AnnData(X)
    gene_counts = np.sum(adata.X == False, axis=0)
    genes_to_keep_mask = gene_counts >= 10
     
    X = X.values[:, genes_to_keep_mask]
  
    return X

def process_and_keep_names(df, min_cells=1, do_normalize=False, do_log=True, target_sum=1e4):
    """
    Lọc gene và chuẩn hóa dữ liệu, giữ nguyên tên cell và gene.
    
    Parameters:
    - df: DataFrame với index là tên cell, columns là tên gene
    - min_cells: số cell tối thiểu mà gene phải có giá trị != False (hoặc > 0)
    - do_normalize: có chuẩn hóa tổng mỗi cell không
    - do_log: có áp dụng log1p không
    - target_sum: giá trị chuẩn hóa tổng mỗi cell
    
    Returns:
    - DataFrame đã xử lý với tên cell và gene được giữ nguyên
    """
    # Lưu tên cell và gene
    cell_names = df.index
    gene_names = df.columns
    
    # Lọc gene: giữ những gene có ít nhất min_cells cell biểu hiện
    X = df.values
    gene_counts = np.sum(X != False, axis=0) if X.dtype == bool else np.sum(X > 0, axis=0)
    genes_to_keep_mask = gene_counts >= min_cells
    
    # Lọc dữ liệu và tên gene
    X_filtered = X[:, genes_to_keep_mask].astype(np.float32)
    gene_names_filtered = gene_names[genes_to_keep_mask]
    
    print(f"[INFO] Filtered genes: {np.sum(genes_to_keep_mask)} kept out of {len(genes_to_keep_mask)}")
    
    # Chuẩn hóa và log transform
    X_processed = normalize_and_log_single(
        X_filtered, 
        do_normalize=do_normalize, 
        do_log=do_log, 
        target_sum=target_sum
    )
    
    # Tạo DataFrame mới với tên cell và gene
    df_processed = pd.DataFrame(
        X_processed, 
        index=cell_names, 
        columns=gene_names_filtered
    )
    
    return df_processed

if __name__ == '__main__':
    for droprate in range(20, 100, 10):
        time_start = time.time()
        X_true, X_miss, X_mask = load_and_filter_data_n(droprate)
        X_miss = normalize_and_log_single(X_miss, do_normalize=True, do_log=True)
        X_true = normalize_and_log_single(X_true, do_normalize=True, do_log=True)

        pd.DataFrame(X_miss.T).to_csv(f'demo_data/miss_{droprate}.csv')
        pd.DataFrame(X_true).to_csv(f'demo_data/true_{droprate}.csv')
        
        #normalize truecount
        # X_mask = np.where(X_mask, 0, 1)
        # pd.DataFrame(X_mask.T).to_csv(f'./demo_data/norm_mask_{droprate}.csv')
        print(f'drop rate {droprate}% is compelete: {time.time()-time_start:.2f}s')

    
    # X_true, X_miss, X_mask = load_and_filter_data_n(20)
    # print(X_miss.shape, X_true.shape, X_mask.shape)
    
    # for index in range(20, 100, 10):
    #     # os.mkdir(path=f'D:\\scRMD\\sim.Tung.process\\sim.Tung.drop{index}')
        

    #     X_true, X_miss, X_mask = load_and_filter_data_n(index)
    #     X_miss = normalize_and_log_single(X_miss, do_normalize=False, do_log=True)
    #     X_true = normalize_and_log_single(X_true, do_normalize=False, do_log=True)

    #     pd.DataFrame(X_miss.T).to_csv(f'demo_data/miss.csv')
    #     pd.DataFrame(X_mask.T).to_csv(f'demo_data/dropout.csv')
    #     pd.DataFrame(X_true).to_csv(f'demo_data/true.csv')

