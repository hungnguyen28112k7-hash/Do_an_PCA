import numpy as np


def data_standardization(raw_data_matrix, missing_threshold=0.5):
    """
    Hàm chuẩn hóa dữ liệu tài chính (Robust Scaler) tích hợp khiên phòng thủ đa tầng.
    - missing_threshold: Ngưỡng loại bỏ cột. Mặc định 0.5 nghĩa là cột nào mất hơn 50% dữ liệu sẽ bị xóa bỏ.
    """
    
    # =====================================================================
    # --- LỚP GIÁP 0: TIỀN XỬ LÝ - TIÊU DIỆT CỘT CHẾT LÂM SÀNG ---
    # =====================================================================
    # 1. Tính tỷ lệ ô bị khuyết (NaN) của từng cột. 
    # Ví dụ cột có 10 dòng, 6 dòng NaN -> Tỷ lệ là 0.6
    nan_ratio = np.isnan(raw_data_matrix).mean(axis=0)
    
    # 2. Tạo mặt nạ Boolean: Chỉ giữ lại các cột có tỷ lệ hỏng HƠN MỨC CHO PHÉP (VD: < 50%)
    valid_columns_mask = nan_ratio < missing_threshold
    
    # 3. Phẫu thuật cắt bỏ: Lọc ma trận gốc, vứt vĩnh viễn các cột rác ra ngoài
    clean_matrix = raw_data_matrix[:, valid_columns_mask]
    
    # 4. Chặn đứng thảm họa toàn diện: Nếu ma trận sau khi cắt không còn cột nào (toàn rác)
    if clean_matrix.shape[1] == 0:
        raise ValueError("LỖI HỆ THỐNG: Toàn bộ dữ liệu đầu vào đều chứa lượng NaN vượt ngưỡng an toàn. Dừng luồng thực thi.")

    # =====================================================================
    # CHUẨN HÓA TRÊN MA TRẬN ĐÃ SẠCH (clean_matrix)
  
        
        # Bước 1: Dời tâm bằng Trung vị (Median)
    median_vector = np.nanmedian(clean_matrix, axis=0)
    centered_matrix = clean_matrix - median_vector
        
        # Bước 2: Tính Khoảng tứ phân vị (IQR)
    q75_vector = np.nanpercentile(clean_matrix, 75, axis=0)
    q25_vector = np.nanpercentile(clean_matrix, 25, axis=0)
    iqr_vector = q75_vector - q25_vector
        
    # --- LỚP GIÁP 1: Ngưỡng dung sai (Tolerance Threshold) ---
    threshold = 1e-8
    
    # Bước A: Tạo một mảng logic (True/False) để định vị các cột rác/tĩnh
    is_noise_mask = (iqr_vector < threshold)
    
    # Bước B: Sử dụng np.where để thay thế có điều kiện
    # Cú pháp: np.where(điều kiện, giá trị_nếu_ĐÚNG, giá trị_nếu_SAI)
    # Logic: Nếu phát hiện rác (True), thay bằng 1.0. Nếu là dữ liệu xịn (False), giữ nguyên giá trị cũ.
    iqr_vector = np.where(is_noise_mask, 1.0, iqr_vector)
    
    # --- LỚP GIÁP 2: Chia tỷ lệ trong sạch tuyệt đối ---
    robust_scaled_matrix = centered_matrix / iqr_vector
    
    # =====================================================================
    # --- LỚP GIÁP 3: LẮP CHÂN GIẢ (ZERO IMPUTATION) ---
    # =====================================================================
    # Tiêu diệt triệt để tàn dư của virus NaN trước khi xuất xưởng ma trận.
    # Những ô NaN (do thiếu dữ liệu giao dịch) lúc này sẽ được trám bằng 0.0
    # Số 0 đại diện cho "không có biến động so với trung vị", giữ cho 
    # hệ thống trung hòa và không làm sập phép nhân ma trận ở bước sau.
    robust_scaled_matrix = np.nan_to_num(robust_scaled_matrix, nan=0.0)
    
    # =====================================================================
    # TRẢ VỀ: KẾT QUẢ VÀ BẢN ĐỒ ÁNH XẠ
    # =====================================================================
    return robust_scaled_matrix, valid_columns_mask
    


def build_covariance_matrix(standardized_matrix):
    # Extract the number of data points (rows)
    N = standardized_matrix.shape[0]
    
    # Calculate the covariance matrix using matrix multiplication (Dot Product)
    # Formula: S = (X^T @ X) / (N - 1)
    covariance_matrix = (standardized_matrix.T @ standardized_matrix) / (N - 1)
    
    return covariance_matrix