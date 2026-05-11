import numpy as np
import matplotlib.pyplot as plt

# --- IMPORT MODULE CỦA CÁC THÀNH VIÊN ---
from pca import data_standardization, build_covariance_matrix
from eigenvectors_eigenvalues import calculate_eigen_components

# =====================================================================
# HÀM CỦA BẠN: VẼ BIỂU ĐỒ KÉP (BẢNG SỐ LIỆU VÀ BIỂU ĐỒ PCA)
# =====================================================================
def plot_pca_results(original_data, projection, eigenvalues):
    """
    Hàm vẽ so sánh:
    - Bên trái: Bảng số liệu thô trước PCA (Hiển thị các dòng đầu).
    - Bên phải: Biểu đồ phân tán sau khi giảm chiều (PC1 và PC2).
    """
    if projection.shape[1] < 2:
        print("Dữ liệu chỉ có 1 chiều, không thể vẽ đồ thị 2D.")
        return

    # Tạo một khung Figure chứa 2 vùng (1 hàng, 2 cột)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # ---------------------------------------------------------
    # BÊN TRÁI: BẢNG SỐ LIỆU TRƯỚC PCA
    # ---------------------------------------------------------
    axes[0].axis('off')   # Tắt các trục tọa độ X, Y
    axes[0].axis('tight') # Ép khung hiển thị vừa vặn
    
    # Cài đặt số dòng hiển thị (để tránh chữ bị quá nhỏ)
    display_rows = 15 
    
    # Cắt lấy số dòng cần thiết và làm tròn 2 chữ số thập phân cho đẹp
    table_data = np.round(original_data[:display_rows, :], 2)
    
    # Tạo danh sách tên cột tự động dựa trên số chiều dữ liệu gốc
    col_labels = [f"Đặc trưng {i+1}" for i in range(original_data.shape[1])]
    
    # Vẽ bảng lên trục tọa độ bên trái
    table = axes[0].table(cellText=table_data, 
                          colLabels=col_labels, 
                          loc='center', 
                          cellLoc='center')
    
    # Trang trí bảng
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5) # Kéo giãn chiều cao các hàng ra 1.5 lần để dễ đọc
    
    axes[0].set_title(f'TRƯỚC PCA (Trích xuất {display_rows} dòng đầu)', fontsize=13, fontweight='bold')

    # ---------------------------------------------------------
    # BÊN PHẢI: BIỂU ĐỒ SAU KHI PCA
    # ---------------------------------------------------------
    total_variance = np.sum(eigenvalues)
    pc1_variance = (eigenvalues[0] / total_variance) * 100
    pc2_variance = (eigenvalues[1] / total_variance) * 100

    axes[1].scatter(projection[:, 0], projection[:, 1], 
                    c='#1f77b4', edgecolors='black', s=60, alpha=0.8)
    
    axes[1].set_title('SAU PCA (Không gian mới PC1 vs PC2)', fontsize=13, fontweight='bold')
    axes[1].set_xlabel(f'Thành phần chính 1 (PC1) - {pc1_variance:.1f}% phương sai', fontsize=12)
    axes[1].set_ylabel(f'Thành phần chính 2 (PC2) - {pc2_variance:.1f}% phương sai', fontsize=12)
    
    axes[1].axhline(0, color='gray', linestyle='--', linewidth=1)
    axes[1].axvline(0, color='gray', linestyle='--', linewidth=1)
    axes[1].grid(True, linestyle=':', alpha=0.7)
    
    # Tiêu đề tổng
    plt.suptitle('SO SÁNH BẢNG DỮ LIỆU GỐC VÀ BIỂU ĐỒ SAU PCA', fontsize=16, fontweight='heavy', color='navy')
    plt.tight_layout()
    plt.show()

# =====================================================================
# LUỒNG CHẠY CHÍNH
# =====================================================================
if __name__ == "__main__":
    try:
        # Tạo 50 mẫu dữ liệu
        np.random.seed(42)
        x = np.linspace(0, 100, 50)
        y = 2 * x + np.random.normal(0, 5, 50) # y phụ thuộc tuyến tính vào x
        z = np.random.normal(0, 10, 50)        # z là nhiễu ngẫu nhiên

        raw_matrix = np.column_stack((x, y, z))
        
        # --- THỰC THI PHẦN 1 (KHÁNH) ---
        print("Đang chạy Phần 1: Tiền xử lý...")
        scaled_data, valid_mask = data_standardization(raw_matrix)
        cov_matrix = build_covariance_matrix(scaled_data)
        
        # --- THỰC THI PHẦN 2 (TUẤN) ---
        print("Đang chạy Phần 2: Tìm Trị riêng & Vector riêng...")
        sorted_eigenvalues, sorted_eigenvectors = calculate_eigen_components(cov_matrix)
        
        # --- THỰC THI PHẦN 3 (CỦA BẠN) ---
        print("Đang chạy Phần 3: Chiếu dữ liệu và vẽ biểu đồ/bảng...")
        num_components = 2 
        W = sorted_eigenvectors[:, :num_components] 
        projection = scaled_data @ W 
        
        # Gọi hàm: Truyền scaled_data vào để nó vẽ thành bảng số liệu bên trái
        plot_pca_results(scaled_data, projection, sorted_eigenvalues)
        
        print("\n[THÀNH CÔNG] Thuật toán PCA đã hoàn tất!")

    except Exception as e:
        print(f"\n[LỖI HỆ THỐNG]: {e}")