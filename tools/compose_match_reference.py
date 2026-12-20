import sys, os; sys.path.insert(0,'/home/user/Ai-ui-maker'); os.chdir('/home/user/Ai-ui-maker')
import numpy as np
from PIL import Image, ImageDraw
from app import segment, finish, pipeline, scoring, glass
SP='/tmp/claude-0/s/011110032478/scratchpad/'
U='/root/.claude/uploads/1d2cdbb7-209e-503b-98cf-3b4d71cbc965/'
ref=Image.open(U+'fcdc7cb8-image.jpg').convert('RGB')
inp_full=Image.open(U+'dfb533a4-image.jpg').convert('RGB'); crop=pipeline.auto_crop_box(inp_full); inp=inp_full.crop(crop); IW,IH=inp.size
rend=Image.open(sys.argv[1]).convert('RGB'); RW,RH=rend.size; k=RW/IW
def tomask(m): return m.resize((RW,RH))
# --- selections made on the SketchUp input, carried over to the render (same framing)
gl=None
for x,y in [(204,650),(309,640),(431,600),(536,650)]:
    m,f=segment.select_surface(inp,x/IW,y/IH,16,5,True,key=f'g{x}'); gl=m if gl is None else Image.fromarray(np.maximum(np.array(gl),np.array(m)))
import cv2
_g=(np.array(tomask(gl))>127).astype(np.uint8); _g=cv2.morphologyEx(_g,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
_h=np.zeros_like(_g); cs,_=cv2.findContours(_g,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
for c in cs:
    if cv2.contourArea(c)>400: cv2.fillPoly(_h,[cv2.convexHull(c)],1)
glass_m=Image.fromarray(_h*255)
def rect(x0,y0,x1,y1):
    m=Image.new('L',inp.size,0); ImageDraw.Draw(m).rectangle((x0,y0,x1,y1),fill=255); return tomask(m)
gate_m=rect(395,862,672,1030); plate_m=rect(185,880,285,1000)
sk_in=segment.auto_sky(inp,5)[0]; ib=finish.building_box(inp,sk_in); ib=(int(ib[0]*k),int(ib[1]*k),int(ib[2]*k),int(ib[3]*k)); print('input building box (render px)',ib)
out=finish.remove_region(rend,(312,706,384,732),8)   # hallucinated car
# 1) exact jaali gate + name plate (real text)
tex=ref.crop((565,1092,880,1310)); out=pipeline.apply_texture(out,gate_m,tex,'fit',1.0,1.0,0.35)
out=pipeline.add_text(out,plate_m,"Moliya\nFamily","Serif",(46,46,50),"raised","center")
# 2) sky, side trees, colour grade
out,_=finish.sky_from_reference(out,ref,0.25)
out,sc=finish.add_foliage_from_reference(out,ref,ref_box=(245,1000,150,1360),img_box=ib); print('foliage scale',round(sc,2))
out=finish.grade_to_reference(out,ref,0.75)
# 3) glass, light outline on arches, wall lamps, wet road
ARCHES=[(128,178,388,440,515),(193,240,357,420,512),(258,315,293,380,512),(332,383,350,412,510),(398,452,375,430,505)]
hulls=[finish.pointed_arch((RH,RW),*[int(v*RW/608) if i<2 else int(v*RH/768) for i,v in enumerate(a)]) for a in ARCHES]
_e=cv2.Canny(np.array(inp.resize((RW,RH)).convert('L')),50,130)
for h in hulls: out=finish.dark_glass(out,h,edges=_e)
for h in hulls: out=finish.glow_outline(out,h,strength=0.8)
out=finish.wet_road(out,0.935,0.25)
out=finish.lock_structure(out,inp,float(os.environ.get('LS','0.7')),skip=np.array(tomask(Image.fromarray((np.arange(IH)[:,None]<ib[2]+0)*np.ones((IH,IW),np.uint8)*255)))>127 if False else None)
out.save(sys.argv[2])
st=scoring.structure_score(inp.resize((RW,RH)),out); col,_=scoring.color_score(out,ref,[]); print('structure',st,'colour',col)
