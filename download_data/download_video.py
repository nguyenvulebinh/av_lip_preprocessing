import os
import csv
import time
import subprocess
import requests
from yt_dlp import YoutubeDL

last_id = None  # ID video đã tải gần nhất
download_count = 0  # Số lượng video đã tải
vpn_threshold = 10  # Số video tải trước khi đổi VPN

VPN_LOCATIONS = []  # Danh sách các server VPN
current_vpn_index = 0

def load_vpn_locations():
    """Lấy danh sách các quốc gia từ NordVPN."""
    try:
        result = subprocess.run(["nordvpn", "countries"], stdout=subprocess.PIPE, text=True, check=True)
        countries = result.stdout.strip().split("\n")
        return [country.strip() for country in countries if country.strip()]
    except Exception as e:
        print(f"LỖI: Không lấy được danh sách quốc gia - {e}")
        return []

def get_current_ip():
    """Lấy địa chỉ IP hiện tại."""
    try:
        response = requests.get("https://api64.ipify.org?format=json")
        return response.json().get("ip", "Unknown IP")
    except requests.RequestException:
        return "Error fetching IP"

def switch_vpn():
    """Đổi server VPN sau khi đạt ngưỡng tải video và đảm bảo IP thay đổi."""
    global current_vpn_index, VPN_LOCATIONS

    if not VPN_LOCATIONS:
        print("LỖI: Danh sách VPN trống. Hãy đảm bảo VPN_LOCATIONS được tải trước khi chạy.")
        return

    old_ip = get_current_ip()
    print(f"Current IP: {old_ip}")
    print("INFO: Switching VPN...")

    subprocess.run(["nordvpn", "disconnect"], check=True)
    time.sleep(2)  # Chờ một chút trước khi kết nối lại

    # Chọn server tiếp theo trong danh sách
    current_vpn_index = (current_vpn_index + 1) % len(VPN_LOCATIONS)
    selected_location = VPN_LOCATIONS[current_vpn_index]

    subprocess.run(["nordvpn", "connect", selected_location], check=True)
    
    # Kiểm tra IP mới
    new_ip = get_current_ip()
    retry_count = 0
    while new_ip == old_ip and retry_count < 5:  # Thử lại tối đa 5 lần nếu IP không thay đổi
        print("INFO: IP did not change. Retrying VPN connection...")
        subprocess.run(["nordvpn", "disconnect"], check=True)
        time.sleep(2)
        subprocess.run(["nordvpn", "connect", selected_location], check=True)
        new_ip = get_current_ip()
        retry_count += 1

    if new_ip != old_ip:
        print(f"New IP: {new_ip}")
        print("INFO: VPN switched successfully.")
    else:
        print("WARNING: VPN switch failed to change IP after multiple attempts.")

def download_videos_from_channel(channel_url, output_folder, info_csv):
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
    }

    # Tạo thư mục và file nếu chưa tồn tại
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not os.path.exists(info_csv):
        with open(info_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["Title", "ID", "URL", "Duration (seconds)"])

    # Tải video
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
            save_video_info(video_info, info_csv)
            print(f"INFO: Video saved - {video_info}")

            # Đổi VPN nếu đạt ngưỡng
            if download_count >= vpn_threshold:
                switch_vpn()
                download_count = 0  # Reset bộ đếm
        else:
            print(f"INFO: Duplicate file skipped - {d['filename']}")

def save_video_info(video_info, info_csv):
    """Lưu thông tin video vào file CSV."""
    with open(info_csv, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            video_info['title'], 
            video_info['id'], 
            video_info['url'], 
            video_info['duration']
        ])

if __name__ == "__main__":
    VPN_LOCATIONS = load_vpn_locations() # Tải danh sách VPN
    if not VPN_LOCATIONS:
        print("LỖI: Không tải được danh sách VPN. Thoát chương trình.")
        exit(1)

    channel_url = "https://www.youtube.com/channel/UCQ7d2lO-qGUy6wwM4n3KHfw"  # URL kênh YouTube
    channel_id = channel_url.split("/")[-1]  # Lấy ID kênh từ URL
    output_folder = f"{channel_id}"  # Thư mục lưu video
    info_csv = f"{channel_id}/video_info.csv"  # Tên file CSV lưu thông tin

    download_videos_from_channel(channel_url, output_folder=output_folder, info_csv=info_csv)