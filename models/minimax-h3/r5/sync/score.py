"""CPU post-run diagnostic of a preselected close-up; not a speaker-identity score."""
import sys,os,glob
sys.path.insert(0,'pkgs')
import torch,cv2 as cv,numpy as np,av,python_speech_features as psf,json
from scipy.ndimage import median_filter
from SyncNetModel import S
torch.set_num_threads(4);cv.setNumThreads(1)
model=S()
sd=torch.load('syncnet_v2.model',map_location='cpu',weights_only=True)
missing,unexpected=model.load_state_dict(sd,strict=False)
assert all('num_batches_tracked' in x for x in missing) and not unexpected,(missing,unexpected)
model.eval()
face=cv.FaceDetectorYN.create('face.onnx','',(512,288),.55,.3,100)
def load(path):
 with av.open(path) as c:
  rs=av.AudioResampler(format='s16',layout='mono',rate=16000)
  pcm=[x.to_ndarray().ravel() for f in c.decode(audio=0) for x in rs.resample(f)]
  pcm.extend(x.to_ndarray().ravel() for x in rs.resample(None))
  wav=np.concatenate(pcm)
 with av.open(path) as c:
  frames=[f.to_ndarray(format='bgr24') for f in c.decode(video=0) if 3.7<=float(f.time)<7.4]
  assert len(frames)>=86
 # Video source is exactly 24fps. Select nearest source frame for each 25fps time.
 frames=[frames[round(i*24/25)-89] for i in range(100,175)]
 boxes=[];success=[]
 for i,im in enumerate(frames):
  _,f=face.detect(cv.resize(im,(512,288)))
  if f is None:continue
  x,y,w,h=max(f,key=lambda z:z[2]*z[3])[:4]*2
  if max(w,h)<170:continue
  boxes.append([x+w/2,y+h/2,max(w,h)/2]);success.append(i)
 if len(success)<60:return None,len(success)
 coords=np.array([np.interp(np.arange(75),success,row) for row in np.array(boxes).T])
 alpha=median_filter(coords,size=(1,9),mode='nearest')
 crops=[]
 for frame,(x,y,r) in zip(frames,alpha.T):
  # SyncNet convention: 25% margin each side and 50% below.
  scale=224/(2.5*r)
  mat=np.float32([[scale,0,112-scale*x],[0,scale,scale*(r-y)]])
  crops.append(cv.warpAffine(frame,mat,(224,224),borderValue=(110,110,110)))
 return (np.stack(crops),psf.mfcc(wav,16000)),len(success)
@torch.inference_mode()
def evaluate(path):
 sample,count=load(path)
 if sample is None:return {'valid':False,'coverage':count}
 crops,features=sample
 video=torch.from_numpy(crops).permute(3,0,1,2).float()
 mf=torch.tensor(features.T,dtype=torch.float32)
 lip=torch.cat([model.forward_lip(torch.stack([video[:,i:i+5] for i in range(j,min(j+10,71))])) for j in range(0,71,10)])
 audio=model.forward_aud(torch.stack([mf[:,4*i:4*i+20] for i in range(85,186)])[:,None])
 curve=torch.stack([(lip-audio[j:j+71]).norm(dim=1).mean() for j in range(31)])
 low,index=curve.min(0)
 return dict(valid=True,coverage=count,offset_ms=(int(index)-15)*40,d_min=float(low),confidence=float(curve.median()-low),d_zero=float(curve[15]),curve=curve.tolist())
from pathlib import Path
for video in sys.argv[1:]:
 path=video
 tag=Path(video).stem
 r=evaluate(path)
 print(tag,str(r)[:165],flush=True)
 json.dump(r,open('score-'+tag+'.json','w'))
