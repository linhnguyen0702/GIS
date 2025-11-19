import geopandas as gpd
import os

FILE_PATH = os.path.join('data', 'vietnam_provinces.geojson')
OLD_COLUMN_NAME = 'adm1_name'
NEW_COLUMN_NAME = 'name'

print(f"Đang đọc tệp: {FILE_PATH}...")
try:
    # Đọc tệp GeoJSON
    gdf = gpd.read_file(FILE_PATH)
    
    # Kiểm tra xem cột cũ có tồn tại không
    if OLD_COLUMN_NAME in gdf.columns:
        # Đổi tên cột
        gdf.rename(columns={OLD_COLUMN_NAME: NEW_COLUMN_NAME}, inplace=True)
        
        # Lưu (ghi đè) tệp
        gdf.to_file(FILE_PATH, driver="GeoJSON")
        
        print(f"---")
        print(f"THÀNH CÔNG! Đã đổi tên cột '{OLD_COLUMN_NAME}' thành '{NEW_COLUMN_NAME}'.")
        print("Bạn có thể chạy lại 'python demo.py' ngay bây giờ.")
        print(f"---")
    else:
        print(f"Không tìm thấy cột '{OLD_COLUMN_NAME}'. Có thể tệp đã được sửa?")
        if NEW_COLUMN_NAME in gdf.columns:
            print(f"Cột '{NEW_COLUMN_NAME}' đã tồn tại. Không cần làm gì cả.")

except Exception as e:
    print(f"Đã xảy ra lỗi: {e}")