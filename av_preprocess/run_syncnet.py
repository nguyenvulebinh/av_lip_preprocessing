#!/usr/bin/python
#-*- coding: utf-8 -*-

import time, pdb, argparse, subprocess, pickle, os, gzip, glob
from  tqdm import tqdm
from syncDetector.SyncNetInstance import *

# ==================== PARSE ARGUMENT ====================

parser = argparse.ArgumentParser(description = "SyncNet")
parser.add_argument('--initial_model', type=str, default="model-bin/syncnet_v2.model", help='')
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


# ==================== LOAD MODEL AND FILE LIST ====================

s = SyncNetInstance()

s.loadParameters(opt.initial_model)
print("Model %s loaded."%opt.initial_model)

flist = glob.glob(os.path.join(opt.crop_talking_dir,opt.reference,'0*.avi'))
flist.sort()

# ==================== GET OFFSETS ====================

dists = []
# accepted_list = []
for idx, fname in tqdm(enumerate(flist), desc='Processing syncnet', total=len(flist)):
    try:
        offset, conf, dist = s.evaluate(opt,videofile=fname)
    except:
        offset, conf, dist = None, None, None
    dists.append({
        'offset': offset,
        'conf': conf,
        'dist': dist
    })
    
    # if offset is not None and conf is not None and -15 < offset < 15 and conf > 3:
    #     accepted_list.append(fname)
      
# ==================== PRINT RESULTS TO FILE ====================

with open(os.path.join(opt.work_dir,opt.reference,'activesd.pckl'), 'wb') as fil:
    pickle.dump(dists, fil)
# print(accepted_list)