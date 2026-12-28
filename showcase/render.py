from pathlib import Path
import os,sys,json,math,av,cv2,wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
os.chdir(Path(__file__).resolve().parent)
cv2.setNumThreads(2)
data=Path('../data')
report=json.loads((data/'processed/mission_analytics_summary.json').read_text())
events=report['safety_audit']['violations_log']
C='#56f6e0'; W='#f1f7ff'; M='#96b5cf'; R='#ff6978'; B='#13283d'; V='#aca1ff'
y,x=np.mgrid[:1080,:1920]
g=np.exp(-((x-950)**2+(y-400)**2)/320000)
bg=Image.fromarray(np.stack([5+6*g,12+29*g,25+39*g],2).astype('uint8'))
del x,y,g
for x in range(0,1920,48):
 for y in range(0,1080,48): ImageDraw.Draw(bg).point((x,y),'#346078')
def clip(x):return min(1,max(0,x))
def ease(x):return 1-(1-clip(x))**3
@lru_cache(None)
def font(s,f):return ImageFont.truetype('C:/Windows/Fonts/'+['segoeuib','consola','segoeui'][f]+'.ttf',s)
def frame(t):
 im=bg.copy();d=ImageDraw.Draw(im)
 def txt(x,y,s,n=30,c=W,f=0,a='lm'):d.text((x,y),str(s),font=font(n,f),fill=c,anchor=a)
 def mid(y,*args):txt(960,y,*args,a='mm')
 def box(x,y,w,h,c=B,b=None,r=16):d.rounded_rectangle((x,y,x+w,y+h),r,c,b,2)
 def line(p,c=C,w=3):d.line(p,c,w,joint='curve')
 def logo(x,y,s):
  for pts,c in [([(-1,.65),(0,-1),(.27,-.53),(-.44,.65)],C),([(-.15,.65),(.4,-.28),(1,.65)],W)]:
   d.polygon([(x+i*s,y+j*s) for i,j in pts],c)
 cuts=[0,4,9,15,21,27,34,40,45]
 k=max(i for i,a in enumerate(cuts) if t>=a);u=t-cuts[k];z=cuts[k+1]-t
 if k in (0,7):
  for r in range(130,980,95):
   q=r+int(t*24)%95
   d.arc((960-q,470-q,960+q,470+q),0,360,'#15384d',2)
   d.arc((960-q,470-q,960+q,470+q),t*60+r,t*60+r+32,'#307e88',3)
  if not k:
   Y=345+int(10*math.sin(4*t))+int(140*(1-ease(u)))
   for i in [-1,1]:
    for j in [-1,1]:
     X=960+i*205;h=Y+j*104
     line([(960,Y),(X,h)],'#426579',38);line([(960,Y),(X,h)],'#061221',31)
     d.ellipse((X-99,h-64,X+99,h+64),'#081927','#568698',3)
     for a in [t*13,t*13+math.pi]:
      line([(X,h),(X+84*math.cos(a),h+54*math.sin(a))],'#38566e',13)
     d.ellipse((X-10,h-10,X+10,h+10),C)
   box(881,Y-123,158,246,'#06111d','#6294a6',55);logo(960,Y,43)
   if u<2:line([(500,140+u*204),(1420,140+u*204)],C,2)
  else:logo(960,340,113*ease(u*2))
  mid(662+60*(1-ease(u*1.6)),'AeroVision AI',132)
  mid(808,'Intelligence From Above' if k else 'A E R I A L   /   V I D E O   A N A L Y T I C S',42 if k else 28,C,0 if k else 1)
  if k:
   mid(945,'github.com/abhisheksenku/AeroVision-AI-Dual-Track-Curriculum-Environment-Strategy-Proposal',27,W,1)
 else:
  logo(133,85,28);txt(183,82,'AeroVision AI',34)
  txt(1810,83,'SIMULATED MISSION    /    0%d'%k,25,C,1,'rm')
  title=['','See what others miss.','Real-time Object Tracking','Intelligent Anomaly Detection','From Pixels to Insights','Ask Your Data','Powered by Computer Vision & Generative AI'][k]
  txt(106,213+32*(1-ease(u*2)),title,68 if k==6 else 79)
  line([(110,985),(1810,985)],B,4);line([(110,985),(110+1700*t/45,985)],C,4)
  if k<=3:
   n=min(119,int(u*120/(5 if k==1 else 6)))
   def feed(i):
    cap=caps[i]
    if cap.get(1)!=n:cap.set(1,n)
    return Image.fromarray(cv2.cvtColor(cv2.resize(cap.read()[1][140:580],(1700,585)),cv2.COLOR_BGR2RGB))
   if k==1:
    pic=feed(0);a=int(1700*clip((u-1.1)/2.6))
    if a:pic.paste(feed(1).crop((0,0,a,585)))
    if 0<a<1700:ImageDraw.Draw(pic).line((a,0,a,585),C,6)
    label='01   /   CAMERA INPUT' if a<850 else '01   /   YOLO11 DETECTIONS'
   elif k==2:
    pic=feed(2);label='02   /   BYTETRACK     +     TRACK HISTORY                                      SLOW REPLAY'
    p=ImageDraw.Draw(pic)
    for i in range(max(0,n-40),n+1):
     X=int((40+i*5.5)*1.328);p.ellipse((X-4,242,X+4,250),C)
   else:
    pic=feed(0);p=ImageDraw.Draw(pic,'RGBA');X=int((160+n*5.5)*1.328);hit=X>=646
    color=R if hit else C
    p.rectangle((646,68,1320,312),fill=color+'42',outline=color,width=4)
    for a in range(650,1310,32):p.line((a,315,a+12,331),color,6)
    p.rectangle((max(0,X-319),86,X,286),outline=W,width=4)
    label='03   /   ILLUSTRATIVE ZONE RULE'
   im.paste(pic,(110,301));txt(112,927,label,24,M,1)
   if k==3:txt(1805,925,'BUS ENTERED ZONE' if hit else 'MONITORING',30,color,0,'rm')
  elif k==4:
   for i,(name,value) in enumerate([('TRACKS',report['total_unique_objects']),('SPEED FLAGS',sum(e['rule_type']=='SPEED_VIOLATION' for e in events)),('ZONE FLAGS',sum('ZONE' in e['rule_type'] for e in events))]):
    X=110+575*i;box(X,322,550,190);txt(X+36,375,name,26,M,1);txt(X+35,449,round(value*ease((u-.18*i)/1.8)),77,[C,V,R][i])
   box(110,540,1700,375,'#0c1c30',B)
   txt(155,599,'Cumulative alerts',37);txt(1755,599,'MISSION TIME   /   SECONDS',24,M,1,'rm')
   for i in range(5):
    X=170+i*390;line([(X,666),(X,840)],'#294155',2);txt(X,870,str(i),24,M,1,'mm')
   pts=[(170,835)];a=4*clip((u-.35)/4.4)
   for i,e in enumerate(sorted(events,key=lambda e:e['timestamp_sec'])):
    x=e['timestamp_sec']
    if x<=a:pts.extend([(170+x*390,835-i*21),(170+x*390,814-i*21)])
   X=170+a*390;Y=pts[-1][1];line(pts+[(X,Y)],C,5);d.ellipse((X-9,Y-9,X+9,Y+9),C)
  elif k==5:
   box(110,319,1700,592,'#0c1c30',B)
   txt(176,389,'MISSION ASSISTANT    /    DEMO CONVERSATION',25,C,1)
   box(514,454,1210,100,'#243453')
   q='What did the system flag during this flight?'
   txt(563,500,q[:int(u*25)]+('|' if u<1.8 else ''),43)
   if u>2:
    logo(215,651,37)
    for i,s in enumerate(['The system flagged 8 events across 6 tracks.','7 were speed alerts. One was a zone alert.','Review the zone alert at 0.67 s. The model labeled','the object as a traffic light.']):
     txt(292,641+i*63,s[:int(max(0,u-2-i*.87)*56)],39,C if i==0 else W,0 if i==0 else 2)
  else:
   nodes=[(335,455,'YOLO11','Detection'),(960,455,'ByteTrack','Tracking'),(1585,455,'FastAPI','Mission data'),(1585,778,'LangGraph','Agent workflow'),(960,778,'Qdrant','Retrieval'),(335,778,'Gemini','Report generation')]
   for i,(x,y,name,note) in enumerate(nodes):
    a=clip((u-.68*i)*2)
    if not a:continue
    if i:
     X,Y=nodes[i-1][:2];line([(X,Y),(x,y)],'#33536a',4)
     f=(u*1.2)%1;X+=(x-X)*f;Y+=(y-Y)*f;d.ellipse((X-9,Y-9,X+9,Y+9),C)
   for i,(x,y,name,note) in enumerate(nodes):
    a=ease((u-.68*i)*2)
    if a:
     y+=50*(1-a);box(x-218,y-103,436,206,B,C if i<3 else V)
     txt(x,y-25,name,48,W,0,'mm');txt(x,y+43,note,28,C if i<3 else V,1,'mm')
 fade=min(1,(u+.02)*5,z*(2 if k==7 else 5))
 return im if fade>=1 else Image.blend(bg,im,fade)
caps=[cv2.VideoCapture('../data/'+s+'.mp4') for s in ['samples/drone_flight_sample','processed/annotated_drone_flight','processed/tracked_drone_flight']]
if 'preview' in sys.argv:
 sheet=Image.new('RGB',(1000,1128))
 for i,t in enumerate([2,7,13,19,26,33,39,43]):sheet.paste(frame(t).resize((500,282)),(500*(i%2),282*(i//2)))
 sheet.save('check.jpg',quality=93);quit()

reuse='remix' in sys.argv
out=av.open('mix.mp4' if reuse else 'AeroVision.mp4','w',options={'movflags':'+faststart'})
if reuse:
 src=av.open('AeroVision.mp4')
 v=out.add_stream_from_template(src.streams.video[0])
 packets=iter(src.demux(video=0))
else:
 v=out.add_stream('libx264',rate=30);v.width=1920;v.height=1080;v.pix_fmt='yuv420p';v.options={'preset':'veryfast','crf':'17'}
a=out.add_stream('aac',rate=48000);a.layout='stereo';a.bit_rate=192000
with wave.open(str(next(Path('.').glob('music*.wav')))) as w:
 assert (w.getframerate(),w.getnchannels())==(48000,2)
 samples=np.frombuffer(w.readframes(2160000),dtype='<i2').reshape(-1,2).T.astype('float32')/32768
# Match the bass pulse across a two-second equal-power crossfade.
start=round(22.484291666666667*48000)
offset=start-8*48000
theta=np.linspace(0,np.pi/2,96000)
samples[:,start:start+96000]=samples[:,start:start+96000]*np.cos(theta)+samples[:,384000:480000]*np.sin(theta)
samples[:,start+96000:]=samples[:,480000:-offset].copy()
for i in range(1350):
 if reuse:out.mux(next(packets))
 else:
  pic=av.VideoFrame.from_image(frame(i/30));pic.pts=i
  for packet in v.encode(pic):out.mux(packet)
 snd=av.AudioFrame.from_ndarray(samples[:,1600*i:1600*i+1600].copy(),format='fltp',layout='stereo');snd.sample_rate=48000;snd.pts=i*1600
 for packet in a.encode(snd):out.mux(packet)
 if i%300==0:print(i,flush=True)
for stream in ((a,) if reuse else (v,a)):
 for packet in stream.encode():out.mux(packet)
out.close()

if reuse:
 src.close()
 Path('mix.mp4').replace('AeroVision.mp4')
