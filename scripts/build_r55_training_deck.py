"""生成五页中文训练方案；视频来自用户桌面，截取且不保留音轨。"""
from pathlib import Path
import cv2
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT=Path('D:/doom')
OUT=ROOT/'docs'/'R55-training-plan.pptx'
ASSET=ROOT/'runs'/'r55-presentation-assets'
ASSET.mkdir(exist_ok=False)
source=Path('C:/Users/1/Desktop/果蝇脑网-R34-实机对准停稳.mp4')
cap=cv2.VideoCapture(str(source))
fps=cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_MSEC,18000)
ok,frame=cap.read()
assert ok
h,w=frame.shape[:2]
scale=min(1,1280/w)
size=(int(w*scale)//2*2,int(h*scale)//2*2)
clip=ASSET/'R34-existing-demo-silent.mp4'
writer=cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
cap.set(cv2.CAP_PROP_POS_MSEC,18000)
for _ in range(int(fps*22)):
    ok,frame=cap.read()
    if not ok: break
    writer.write(cv2.resize(frame,size))
writer.release();cap.release()
cap=cv2.VideoCapture(str(clip));ok,frame=cap.read();cap.release();assert ok
poster=ASSET/'R34-poster.png'
Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).save(poster)

prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
BG='101923'; PANEL='192735'; TEXT='F2F6F9'; MUTED='B4C3D0'; ACCENT='65DBBC'; LINE='304657'
def rgb(s):return RGBColor.from_string(s)
def box(sl,x,y,w,h,fill=PANEL):
    sh=sl.shapes.add_shape(1,Inches(x),Inches(y),Inches(w),Inches(h));sh.fill.solid();sh.fill.fore_color.rgb=rgb(fill);sh.line.fill.background();return sh

def text(sl,x,y,w,h,s,size=18,color=TEXT,bold=False):
    tf=sl.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame
    tf.word_wrap=True
    for i,line in enumerate(s.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Microsoft YaHei';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color);p.space_after=Pt(8)
    return tf

def base(n,kicker,title,subtitle):
    s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(BG)
    text(s,.55,.23,12,.3,kicker,11,ACCENT,True)
    text(s,.55,.7,12.2,.65,title,30,TEXT,True)
    text(s,.58,1.43,12,.55,subtitle,14,MUTED)
    text(s,.58,7.12,11,.2,'DoomFly  /  内部连接训练方案  /  2026.12.24',10,MUTED)
    text(s,12,7.05,.7,.3,f'{n:02d} / 05',10,ACCENT)
    return s

def note(s,body):s.notes_slide.notes_text_frame.text=body

s=base(1,'01  /  训练目标','从已有转向能力，走向真实怪物视觉对准','第一关只训练一件事：看画面，把可见怪物转到中央，并稳定停住。')
box(s,.58,2.2,7.65,3.95)
text(s,.86,2.48,7.1,.5,'目标行为：看见 → 转向 → 再观察 → 减速 → 停稳',21,ACCENT,True)
text(s,.86,3.25,6.95,2.45,'• 保留原游戏地图、纹理、HUD 与真实怪物，不添加视觉标记。\n• 第一阶段仅开放转向；暂不加入前进、射击和全地图搜索。\n• 从可见、近似静止的单目标起步，再扩展角度、距离与背景。\n• 成功以连续行为衡量，而不只看单张图片上的方向信号。',19)
box(s,8.48,2.2,4.25,3.95)
text(s,8.76,2.48,3.7,.4,'为什么先做这一关？',22,ACCENT,True)
text(s,8.76,3.22,3.65,2.6,'目标清晰：能直接观察。\n\n范围可控：先学对准，再组合动作。\n\n归因明确：新能力应来自脑内连接更新。',19)
note(s,'本页是计划目标，不是当前已完成能力声明。训练对象为由果蝇连接组构建的计算模型，不是活体果蝇。原游戏条件下的新能力需完成留出闭环验证。')

s=base(2,'02  /  训练对象','固定视觉与动作接口，只调脑内已有连接','运行时只接收图像；真实角度仅在离线生成示范标签、计算误差和评分。')
for x,w,t,b in [(0.58,3.85,'固定输入','原始 RGB\n固定复眼投影与视觉处理\n不输入目标坐标、深度或身份'),(4.73,3.85,'可训练部分','已有脑内连接 × 正增益\n以约 16–32 组共享增益起步\n不新增边、不改变兴奋／抑制符号'),(8.88,3.85,'固定输出','具名转向读出\n原动作阈值与转角接口不变\n不训练外部识别器或动作头')]:
    box(s,x,2.27,w,2.75);text(s,x+.23,2.55,w-.46,.4,t,22,ACCENT,True);text(s,x+.23,3.25,w-.46,1.65,b,18)
box(s,.58,5.3,12.15,1.23)
text(s,.85,5.52,11.6,.9,'训练循环：短序列画面 → 脑网输出 → 与示范动作比较 → 更新共享正增益 → 独立重载复测\n共享分组依据通路与扰动响应确定；16–32 组是起始设计，需经控制能力检查后确认。',18)
note(s,'共享正增益是本项目候选设计，不是 FlyGM 原样实现。减少自由度有望改善优化稳定性，但不保证全脑前反向计算按比例提速。游戏引擎不可微部分用示范监督，不声称穿过游戏引擎求梯度。')

s=base(3,'03  /  实施与验收','先确认控制得动，再训练连续对准','每一阶段设置继续条件，优先把计算用在能回答问题的小实验上。')
rows=[('A  控制能力检查','小幅扰动共享增益；比较左／右、中心和空场；核对脑内输出与实际引擎转角。','确认可控且非单侧持续偏转，再进入训练。'),('B  短序列模仿','老师离线生成转向示范；接近中央时减少转动，进入容差后示范停止。','训练场景左右均能对准，并保持原有基础转向表现。'),('C  自主轨迹补标','模型自己运行；收集过冲、欠转和丢失目标的状态，由老师离线补标。','在新角度、位置与背景上，优于冻结及乱标签对照。')]
for i,(a,b,c) in enumerate(rows):
    y=2.15+i*1.23;box(s,.58,y,12.15,1.1);text(s,.8,y+.16,2.4,.7,a,20,ACCENT,True);text(s,3.2,y+.12,5.35,.9,b,16);text(s,8.83,y+.12,3.65,.9,c,16)
text(s,.72,6.02,11.95,.92,'主要指标：进入中央容差并连续保持的成功率；辅助记录用时、过冲、摆动与空场误转。\n统一三组预算和接口；训练前锁定容差、时限与数据划分，新测试场景不用于调参。',17,MUTED)
note(s,'实施顺序为 A→B→C。A不通过时回查候选边组与固定视觉链，不直接放大训练。先小规模筛查，再对有希望设置进行多随机种子复验。原有历史开发集不作为新盲测。')

s=base(4,'04  /  文献依据','借鉴训练原则，不照搬不兼容的输入与输出','三篇原文分别启发：隔离内部学习、降低自由度、针对自身错误补充数据。')
cols=[.58,3.1,6.62,10.08]; widths=[2.4,3.4,3.34,2.65]
heads=['论文与阅读位置','原文提供的依据','本项目采用的思路','保留的边界']
for x,w,t in zip(cols,widths,heads):box(s,x,2.12,w,.52,LINE);text(s,x+.12,2.2,w-.24,.35,t,16,ACCENT,True)
items=[('Cho / Kang / Kim\n§3.1–3.2、附录 B','固定拓扑及输入输出映射；\n训练边权完成符号任务。','固定视觉和动作接口，\n用对照隔离内部连接学习。','视觉任务需单独验证；\n仅开放正增益。'),('FlyGM\n§3.1–3.2、附录 G','先模仿再 PPO；比较逐神经元\n及同类共享描述参数。','先模仿；借鉴共享思想，\n尝试少量脑内连接组增益。','共享边增益是本项目\n设计；不训练外部解码。'),('FLYNN\n§II-B、§II-D','采用 DAgger；学生自己运行，\n新增轨迹继续模仿老师。','采集过冲、欠转等自身状态，\n离线补标签继续学习。','原文输入含目标方向；\n本项目运行只看图像。')]
for i,row in enumerate(items):
    y=2.78+i*1.02
    for x,w,t in zip(cols,widths,row):box(s,x,y,w,.91);text(s,x+.12,y+.12,w-.24,.76,t,15)
text(s,.7,6.04,12,.65,'关键区别：论文中的可训练模块和感官条件不同；论文结果提供方法启发，不等于本项目能力证明。',17,MUTED)
note(s,'参考本地PDF：Cho et al., A Drosophila Whole-Connectome Network Can Learn Human-Designed Cognitive Tasks, arXiv:2610.10014；Jin et al., FlyGM, arXiv:2602.17997v3；Wang & Chen, FLYNN, arXiv:2607.00025。FlyGM固定连接组传播矩阵，并训练神经元描述参数、更新模块、编码及解码等组件。FLYNN把目标相对角度作为风向输入，并非纯视觉目标定位。')

s=base(5,'05  /  效果展示','已有实机演示：真实怪物对准与停稳','演示用于说明目标行为；本轮将进一步验证原游戏背景下的内部连接学习。')
# 视频保持原比例，不裁切；由 PowerPoint 点击播放。
maxw,maxh=8.05,4.66
vh=min(maxh,maxw*size[1]/size[0]);vw=vh*size[0]/size[1]
s.shapes.add_movie(str(clip), Inches(.65), Inches(2.12), Inches(vw), Inches(vh),poster_frame_image=str(poster),mime_type='video/mp4')
box(s,8.95,2.12,3.78,4.66)
text(s,9.2,2.4,3.28,.45,'观看时关注',22,ACCENT,True)
text(s,9.2,3.12,3.25,1.7,'① 左右目标均能产生对应转向\n② 接近中央后停止\n③ 停稳阶段避免来回摆动',18)
text(s,9.2,5.08,3.25,1.35,'素材：桌面 R34 历史实机视频\n条件：受控背景、真实怪物\n性质：已有演示，非本轮训练结果',14,MUTED)
text(s,.72,6.85,8,.22,'点击视频播放 · 22 秒无声节选 · 原视频另附于素材目录',10,MUTED)
note(s,'视频来源：用户桌面 果蝇脑网-R34-实机对准停稳.mp4，第18至40秒。只截取现有视频画面，输出无音轨。该视频为历史R34受控背景演示，不能用于声称本轮已学会原游戏背景中的对准能力；未核验视频中所有历史统计。')
prs.save(OUT)
print('PPTX',OUT,'bytes',OUT.stat().st_size)
print('VIDEO',clip,'bytes',clip.stat().st_size)
print('SLIDES',len(prs.slides))
