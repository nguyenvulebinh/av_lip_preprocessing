videofile=GdfeRPjPgNI.mp4 # Path to the video file
reference=GdfeRPjPgNI # Reference name of the video file, which is the folder name to save the output
data_dir=example/data # Path to the the output folder

# Brefore running the script, please download the pre-trained model from the link below
# sfd_face.pth: https://huggingface.co/nguyenvulebinh/AV-HuBERT/resolve/main/sfd_face.pth
# syncnet_v2.model: https://huggingface.co/nguyenvulebinh/AV-HuBERT/resolve/main/syncnet_v2.model
# Put all the model files in the folder model-bin


# Run the face detector
# Output list of video segments which has face
python run_face_detector.py --videofile $videofile \
                            --reference $reference \
                            --data_dir $data_dir

# Run the talking detector
# Scoring video segments which has talking face
python run_talking_detector.py  --videofile $videofile \
                                --reference $reference \
                                --data_dir $data_dir

# Run the syncnet
# Scoring video segments which has talking face align with audio
python run_syncnet.py   --videofile $videofile \
                        --reference $reference \
                        --data_dir $data_dir

# Run the filter video
python run_filter_videos.py  --reference $reference \
                            --data_dir $data_dir