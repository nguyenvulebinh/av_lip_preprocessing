#!/usr/bin/python
#-*- coding: utf-8 -*-

import time, pdb, argparse, subprocess, pickle, os, gzip, glob, cv2, math
import numpy
from talkingDetector.ASD import ASD
from tqdm import tqdm
from scipy.io import wavfile
import python_speech_features
import torch
import numpy as np
from shutil import rmtree

# ==================== PARSE ARGUMENT ====================

parser = argparse.ArgumentParser(description = "SyncNet")
parser.add_argument('--initial_model', type=str, default="model-bin/finetuning_TalkSet.model", help='')
parser.add_argument('--batch_size', type=int, default='20', help='')
parser.add_argument('--vshift', type=int, default='15', help='')
parser.add_argument('--data_dir', type=str, default='data/work', help='')
parser.add_argument('--videofile', type=str, default='', help='')
parser.add_argument('--reference', type=str, default='', help='')
opt = parser.parse_args()

setattr(opt,'avi_dir',os.path.join(opt.data_dir,'pyavi'))
setattr(opt,'tmp_dir',os.path.join(opt.data_dir,'pytmp'))
setattr(opt,'work_dir',os.path.join(opt.data_dir,'pywork'))
setattr(opt,'crop_dir',os.path.join(opt.data_dir,'pycrop'))
setattr(opt,'crop_talking_dir',os.path.join(opt.data_dir,'pycrop_talking'))

# ========== MAKE NEW DIRECTORIES ==========
if os.path.exists(os.path.join(opt.crop_talking_dir,opt.reference)):
  rmtree(os.path.join(opt.crop_talking_dir,opt.reference))
os.makedirs(os.path.join(opt.crop_talking_dir,opt.reference))


def evaluate_network(files, opt):
    # GPU: active speaker detection by pretrained model
    allScores = []
    # durationSet = {1,2,4,6} # To make the result more reliable
    durationSet = {1,1,1,2,2,2,3,3,4,5,6} # Use this line can get more reliable result
    for file in tqdm(files, total = len(files)):
        fileName = os.path.splitext(file.split('/')[-1])[0] # Load audio and video
        _, audio = wavfile.read(os.path.join(opt.crop_dir, opt.reference, fileName + '.wav'))
        audioFeature = python_speech_features.mfcc(audio, 16000, numcep = 13, winlen = 0.025, winstep = 0.010)
        video = cv2.VideoCapture(os.path.join(opt.crop_dir, opt.reference, fileName + '.avi'))
        videoFeature = []
        while video.isOpened():
            ret, frames = video.read()
            if ret == True:
                face = cv2.cvtColor(frames, cv2.COLOR_BGR2GRAY)
                face = cv2.resize(face, (224,224))
                face = face[int(112-(112/2)):int(112+(112/2)), int(112-(112/2)):int(112+(112/2))]
                videoFeature.append(face)
            else:
                break
        video.release()
        videoFeature = numpy.array(videoFeature)
        length = min((audioFeature.shape[0] - audioFeature.shape[0] % 4) / 100, videoFeature.shape[0])
        audioFeature = audioFeature[:int(round(length * 100)),:]
        videoFeature = videoFeature[:int(round(length * 25)),:,:]
        allScore = [] # Evaluation use model
        for duration in durationSet:
            batchSize = int(math.ceil(length / duration))
            scores = []
            with torch.no_grad():
                for i in range(batchSize):
                    inputA = torch.FloatTensor(audioFeature[i * duration * 100:(i+1) * duration * 100,:]).unsqueeze(0).cuda()
                    inputV = torch.FloatTensor(videoFeature[i * duration * 25: (i+1) * duration * 25,:,:]).unsqueeze(0).cuda()
                    embedA = ASD_MODEL.model.forward_audio_frontend(inputA)
                    embedV = ASD_MODEL.model.forward_visual_frontend(inputV)    
                    out = ASD_MODEL.model.forward_audio_visual_backend(embedA, embedV)
                    score = ASD_MODEL.lossAV.forward(out, labels = None)
                    scores.extend(score)
            allScore.append(scores)
        allScore = numpy.round((numpy.mean(numpy.array(allScore), axis = 0)), 1).astype(float)
        allScores.append(allScore)    
    return allScores


def get_talking_tracks(tracks, scores, track_video_paths):
    track_turns = {}
    silence_talking_duration = 25
    for tidx, track in enumerate(tracks):
        score = scores[tidx]
        track_turns[tidx] = []
        prev_frame_idx = -10000
        current_turn = []
        for fidx, frame in enumerate(track['track']['frame'].tolist()):
            s = score[max(fidx - 2, 0): min(fidx + 3, len(score) - 1)] # average smoothing
            s = np.mean(s).astype(np.float16).tolist()
            
            if s >= 0:
                # Have talking face
                if frame - prev_frame_idx > silence_talking_duration:
                    if len(current_turn) > 0:
                        track_turns[tidx].append(current_turn)
                    current_turn = []
                    
                current_turn.append({
                    "frame":frame,
                    # "s":track['proc_track']['s'][fidx].astype(np.float16).tolist(),
                    # "x":track['proc_track']['x'][fidx].astype(np.float16).tolist(),
                    # "y":track['proc_track']['y'][fidx].astype(np.float16).tolist(),
                })
                prev_frame_idx = frame
            else:
                pass
            
        if len(current_turn) > 0:
            track_turns[tidx].append(current_turn)
        
        # trim talking face from track
        track_video = track_video_paths[tidx]
        offset_frame = track['track']['frame'][0]
        for sub_idx, track_frames in enumerate(track_turns[tidx]):
            start_time = (track_frames[0]['frame'] - offset_frame) / 25
            end_time = (track_frames[-1]['frame'] - offset_frame) / 25
            print(f"Trimming {track_video} from {start_time} to {end_time}")
            if end_time - start_time > 0.5:                
                cropfile = os.path.join(opt.crop_talking_dir,opt.reference,os.path.basename(track_video).replace('.avi',f'_{sub_idx:06d}.avi'))
                command = ("ffmpeg -y -i %s -ss %.3f -to %.3f -c:v copy -c:a copy %s -loglevel panic" % (track_video,start_time,end_time,cropfile)) 
                output = subprocess.call(command, shell=True, stdout=None)
                if output != 0:
                    pdb.set_trace()
          
    # talking_face_tracks is flatten list of talking face tracks
    talking_face_tracks = []
    for turns in track_turns.values():
        talking_face_tracks.extend(turns)
    
    return talking_face_tracks

# ==================== LOAD MODEL AND FILE LIST ====================

ASD_MODEL = ASD()
ASD_MODEL.loadParameters(opt.initial_model)
ASD_MODEL = ASD_MODEL.cuda().eval()
print("Model %s loaded."%opt.initial_model)

flist = glob.glob(os.path.join(opt.crop_dir,opt.reference,'0*.avi'))
flist.sort()

# ==================== Active Speaker Detection ====================

scores = evaluate_network(flist, opt)
tracks = pickle.load(open(os.path.join(opt.work_dir,opt.reference,'tracks.pckl'), 'rb'))
talking_face_tracks = get_talking_tracks(tracks, scores, flist)
      
# ==================== PRINT RESULTS TO FILE ====================

with open(os.path.join(opt.work_dir,opt.reference,'scores.pckl'), 'wb') as fil:
    pickle.dump(scores, fil)
    
with open(os.path.join(opt.work_dir,opt.reference,'talking_tracks.pckl'), 'wb') as fil:
    pickle.dump(talking_face_tracks, fil)