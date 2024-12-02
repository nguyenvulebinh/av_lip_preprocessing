import os
import csv
import time

import random
import subprocess
from yt_dlp import YoutubeDL

def get_countries():
    """Lấy danh sách các quốc gia từ NordVPN."""
    try:
        result = subprocess.run(["nordvpn", "countries"], stdout=subprocess.PIPE, text=True, check=True)
        countries_raw = result.stdout.strip().split("\n")
        countries = []
        for line in countries_raw:
            # Loại bỏ các dòng trống và xử lý chuỗi để tách từng quốc gia
            countries.extend(line.split())
        return [country.strip() for country in countries if country.strip()]
    except Exception as e:
        print(f"LỖI: Không lấy được danh sách quốc gia - {e}")
        return []


def switch_vpn():
    """Đổi server VPN dựa trên quốc gia ngẫu nhiên."""
    global VPN_LOCATIONS

    print("INFO: Switching VPN...")

    subprocess.run(["nordvpn", "disconnect"], check=True)
    time.sleep(2)

    selected_location = random.choice(VPN_LOCATIONS)
    print(f"INFO: Connecting to {selected_location}...")

    subprocess.run(["nordvpn", "connect", selected_location], check=True)
    print("INFO: VPN switched successfully.")

def download_channel(channel_url, output_folder, info_csv):
    """Tải video từ một kênh YouTube."""
    ydl_opts = {
        'outtmpl': f'{output_folder}/%(id)s.%(ext)s',  # Đặt tên file theo video ID
        'format': 'bestvideo+bestaudio/best',  # Tải video chất lượng cao nhất
        'merge_output_format': 'mp4',  # Định dạng hợp nhất video/audio
        'progress_hooks': [lambda d: download_video(d, info_csv)], 
        'postprocessors': [{
            'key': 'FFmpegVideoConvertor',
            'preferedformat': 'mp4',
        }],
        'retries': 3,  # Thử lại tối đa 3 lần nếu gặp lỗi
        'socket_timeout': 30,  # Tăng thời gian chờ kết nối
    }

    # Tạo thư mục và file nếu chưa tồn tại
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not os.path.exists(info_csv):
        with open(info_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["Title", "ID", "URL", "Duration (seconds)"])

    # Tải video
    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([channel_url])
    except Exception as e:
        print(f"ERROR: Download failed - {e}. Switching VPN and retrying...")
        switch_vpn()
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([channel_url])
        
def download_video(d, info_csv):
    """Xử lý từng video tải xuống."""
    global last_id, download_count

    if d['status'] == 'finished':
        video_id = d['info_dict'].get('id', 'N/A')

        if video_id != last_id:
            last_id = video_id
            download_count += 1
            video_info = {
                'title': d['info_dict'].get('title', 'N/A'),
                'id': video_id,
                'url': d['info_dict'].get('webpage_url', 'N/A'),
                'duration': d['info_dict'].get('duration', 'N/A'),
            }
            save_info(video_info, info_csv)
            print(f"INFO: Video saved - {video_info}")

            # Đổi VPN nếu đạt ngưỡng
            if download_count >= vpn_threshold:
                switch_vpn()
                download_count = 0  # Reset bộ đếm
        else:
            print(f"INFO: Duplicate file skipped - {d['filename']}")

def save_info(video_info, info_csv):
    """Lưu thông tin video vào file CSV."""
    with open(info_csv, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            video_info['title'], 
            video_info['id'], 
            video_info['url'], 
            video_info['duration']
        ])
        
# if __name__ == "__main__":
#     last_id = None  # ID video đã tải gần nhất
#     download_count = 0  # Số lượng video đã tải
#     vpn_threshold = 1  # Số video tải trước khi đổi VPN

#     VPN_LOCATIONS = get_countries() # Tải danh sách VPN
#     if not VPN_LOCATIONS:
#         exit(1)

#     channel_url = "https://www.youtube.com/channel/UCQ7d2lO-qGUy6wwM4n3KHfw"  # URL kênh YouTube
#     channel_id = channel_url.split("/")[-1]  # Lấy ID kênh từ URL
#     output_folder = f"{channel_id}"  # Thư mục lưu video
#     info_csv = f"{channel_id}/video_info.csv"  # Tên file CSV lưu thông tin

#     download_channel(channel_url, output_folder=output_folder, info_csv=info_csv)