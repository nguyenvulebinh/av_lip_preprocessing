import pickle
import os
import re
from tqdm import tqdm
from shutil import copy2, rmtree
import argparse

# ==================== PARSE ARGUMENT ====================
parser = argparse.ArgumentParser(description = "Filter Videos")
parser.add_argument('--data_dir', type=str, default='data/work', help='')
parser.add_argument('--reference', type=str, default='', help='')
opt = parser.parse_args()

setattr(opt,'work_dir',os.path.join(opt.data_dir,'pywork'))
setattr(opt,'crop_talking_dir',os.path.join(opt.data_dir,'pycrop_talking'))
setattr(opt, 'filter_dir', os.path.join(opt.data_dir, "pyfilter"))


# ========== MAKE NEW DIRECTORIES ==========

if os.path.exists(os.path.join(opt.filter_dir, opt.reference)):
    rmtree(os.path.join(opt.filter_dir, opt.reference))
os.makedirs(os.path.join(opt.filter_dir, opt.reference))

# ==================== LOAD SCORES ====================

def load_scores(file_path):
    """Load the activesd.pckl file containing dists."""
    with open(file_path, 'rb') as f:
        return pickle.load(f)


# ==================== FILTER AND COPY ====================

def filter_and_copy_videos(dists, source_dir, target_dir):
    """
    Filter videos based on conf > 3 and |offset| < 10, and copy to target directory.
    """
    # Lấy danh sách tệp trong thư mục nguồn và sắp xếp theo số trong tên file
    def extract_index(filename):
        match = re.match(r"(\d{5})_000000\.avi", filename)
        return int(match.group(1)) if match else float('inf')  # Đưa file không khớp ra cuối danh sách

    source_files = sorted(os.listdir(source_dir), key=extract_index)

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)  # Tạo thư mục đích nếu chưa tồn tại

    for idx, (result, video_filename) in tqdm(
        enumerate(zip(dists, source_files)),
        desc="Filtering videos",
        total=len(dists)
    ):
        offset = result.get('offset')
        conf = result.get('conf')

        # Kiểm tra điều kiện lọc
        if offset is not None and conf is not None and abs(offset) < 10 and conf > 3:
            source_path = os.path.join(source_dir, video_filename)
            target_path = os.path.join(target_dir, video_filename)

            if os.path.exists(source_path):
                copy2(source_path, target_path)
            else:
                print(f"Source video not found: {source_path}")

# ==================== RUN AND SAVE VIDEO ====================

activesd_path = os.path.join(opt.work_dir, opt.reference, 'activesd.pckl')
videos_dir= os.path.join(opt.crop_talking_dir, opt.reference)
filter_videos = os.path.join(opt.filter_dir, opt.reference)

dists = load_scores(activesd_path)
filter_and_copy_videos(dists, videos_dir, filter_videos)