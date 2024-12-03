import argparse
import download_video as downloader

def main():
    parser = argparse.ArgumentParser(description="Tải video từ kênh YouTube với hỗ trợ VPN.")
    parser.add_argument("--channel_url", type=str, help="URL của kênh YouTube cần tải")
    parser.add_argument("--vpn_threshold", type=int, default=10, help="Số video tải trước khi đổi VPN")
    parser.add_argument("--video_limit", type=int, default=None, help="Số lượng video tối đa cần tải")
    parser.add_argument("--switch_enable", action='store_true', default=False, help="Bật hoặc tắt tính năng đổi VPN")
    args = parser.parse_args()

    channel_url = args.channel_url
    channel_id = channel_url.split("/")[-1]  # Lấy ID kênh từ URL
    output_folder = f"{channel_id}"  # Thư mục lưu video
    info_csv = f"{channel_id}/video_info.csv"  # Tên file CSV lưu thông tin

    downloader.vpn_threshold = args.vpn_threshold
    downloader.video_limit = args.video_limit
    downloader.last_id = None  # ID video đã tải gần nhất
    downloader.download_count = 0  # Số lượng video đã tải

    # Tải danh sách quốc gia VPN
    downloader.VPN_LOCATIONS = downloader.get_countries()
    if not downloader.VPN_LOCATIONS:
        print("LỖI: Không tải được danh sách VPN. Kết thúc chương trình.")
        return

    # Gọi hàm tải video
    downloader.download_channel(channel_url, output_folder, info_csv, enable_switch=args.switch_enable)

if __name__ == "__main__":
    main()