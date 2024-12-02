videofile=/export/data1/data/binhnguyen/workspaces/av_preprocess/example/raw_video/GdfeRPjPgNI.mp4
reference=GdfeRPjPgNI
data_dir=example/data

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