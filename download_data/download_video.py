"""
    pip install -U yt-dlp
"""

import os
import csv
from yt_dlp import YoutubeDL

last_id = None  # biến lưu id file video đã lưu gần nhất

def download_videos_from_channel(channel_url, output_folder="videos", info_csv="video_info.csv"):
    # Cấu hình yt-dlp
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

    # Tạo thư mục và tệp nếu chưa tồn tại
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
    global last_id

    if d['status'] == 'finished':
        id = d['info_dict'].get('id', 'N/A')

        if id != last_id:
            last_id = id
            video_info = {
                'title': d['info_dict'].get('title', 'N/A'),
                'id': id,
                'url': d['info_dict'].get('webpage_url', 'N/A'),
                'duration': d['info_dict'].get('duration', 'N/A'),
            }
            save_video_info(video_info, info_csv)
            print(f"INFO: Video saved - {video_info}")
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
    channel_url = "https://www.youtube.com/channel/UCQ7d2lO-qGUy6wwM4n3KHfw"
    channel_id = channel_url.split("/")[-1]
    download_videos_from_channel(channel_url, output_folder=channel_id, info_csv=f'{channel_id}/video_info.csv')